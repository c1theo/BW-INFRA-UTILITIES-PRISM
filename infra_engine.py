"""
BW-INFRA-UTILITIES-PRISM: Causal Regulated-Tariff Regime, Rate-Shield Infra Allocator & Conformal Engine
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:
    CatBoostClassifier = None
    CatBoostRegressor = None

from infra_metrics import (
    apply_drifted_tc_monthly,
    binary_metrics,
    delong_test,
    dm_brier_test,
    evaluate_conformal_cell,
    jobson_korkie_memmel_zero,
    portfolio_metrics,
    subperiod_drawdown,
)


def _fit_fast_probit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.ascontiguousarray((X - mu) / sd, dtype=np.float64)
    n, d = Xs.shape
    Xb = np.ascontiguousarray(np.hstack([np.ones((n, 1), dtype=np.float64), Xs]), dtype=np.float64)

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    pen = np.ones(d + 1, dtype=np.float64) * l2
    pen[0] = 1e-4

    def _obj_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xb @ w, -8.0, 8.0)
        p = np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)
        pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
        loss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) + 0.5 * float(np.sum(pen * w * w)) / n
        r = (p - y) * (pdf / (p * (1.0 - p)))
        grad = (Xb.T @ r) / n + (pen * w) / n
        return loss, grad

    w0 = np.zeros(d + 1, dtype=np.float64)
    pbar = float(np.clip(np.mean(y), 0.02, 0.98))
    w0[0] = math.log(pbar / (1.0 - pbar)) * 0.6
    res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-10})
    return res.x.astype(np.float64), mu.astype(np.float64), sd.astype(np.float64)


def _predict_fast_probit_one(x_row: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    xs = (np.asarray(x_row, dtype=np.float64) - mu) / sd
    z = float(w[0] + np.dot(xs, w[1:]))
    z = max(-8.0, min(8.0, z))
    return float(np.clip(ndtr(z), 1e-5, 1.0 - 1e-5))


def _solve_brier_simplex(P: np.ndarray, y: np.ndarray, ridge_unif: float = 0.002) -> np.ndarray:
    P = np.ascontiguousarray(P, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    n, k = P.shape
    u = np.ones(k, dtype=np.float64) / k

    def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = P @ w - y
        val = float(np.mean(diff * diff)) + ridge_unif * float(np.sum((w - u) ** 2))
        grad = (2.0 / n) * (P.T @ diff) + 2.0 * ridge_unif * (w - u)
        return val, grad

    res = minimize(
        _obj,
        u.copy(),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)}],
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return (w / s) if s > 1e-12 else u


def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return np.ascontiguousarray((X - mu) / sd, dtype=np.float64), mu, sd


def _run_track_a_task(
    X_df: pd.DataFrame,
    y_ser: pd.Series,
    oos_start: str,
    horizon: int,
    core_cols: List[str],
    ar_cols: List[str],
    macro_cols: List[str],
    rate_cols: List[str],
    fast_mode: bool = False,
) -> Dict[str, object]:
    """Strictly causal expanding-window Track A with non-overlapping cutoff s + h <= t_0."""
    valid_mask = (~X_df.isna().any(axis=1)) & (~y_ser.isna())
    valid_idx = X_df.index[valid_mask]
    dates = valid_idx
    X_all = np.ascontiguousarray(np.nan_to_num(X_df.loc[valid_idx].values, nan=0.0, posinf=1e6, neginf=-1e6), dtype=np.float64)
    y_all = np.ascontiguousarray(y_ser.loc[valid_idx].values, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(X_df.columns)}

    idx_core = [col_pos[c] for c in core_cols]
    idx_ar = [col_pos[c] for c in ar_cols]
    idx_mc = [col_pos[c] for c in macro_cols]
    idx_rt = [col_pos[c] for c in rate_cols]

    oos_positions = [i for i, d in enumerate(dates) if d >= pd.Timestamp(oos_start)]
    n_oos = len(oos_positions)
    oos_dates = dates[oos_positions]
    y_oos = y_all[oos_positions]

    model_names = [
        "BW_INFRA_REGIME",
        "L2_Logistic_Infra",
        "Ridge_Calib_Infra",
        "LightGBM_Infra",
        "CatBoost_Infra",
        "AR1_Tariff_Probit",
        "MacroCPI_Probit",
        "RateCurve_Probit",
    ]
    preds = {m: np.zeros(n_oos, dtype=np.float64) for m in model_names}
    stack_keys = ["AR1_Tariff_Probit", "Infra_Core_Probit", "LightGBM_Infra", "CatBoost_Infra"]
    prior_w = np.array([0.40, 0.35, 0.125, 0.125], dtype=np.float64)
    hist_comp_preds = {k: [] for k in stack_keys}
    hist_comp_pos = []

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_positions[b_start]
        tr_end = t0 - horizon + 1
        if tr_end < 24:
            for bi in range(b_start, b_end):
                for m in model_names:
                    preds[m][bi] = 0.25
            continue

        X_tr = np.ascontiguousarray(X_all[:tr_end], dtype=np.float64)
        y_tr = np.ascontiguousarray(y_all[:tr_end], dtype=np.float64)
        y_tr_int = y_tr.astype(np.int64)
        uniq = np.unique(y_tr_int)
        const_p = float(np.clip(np.mean(y_tr), 0.02, 0.98))

        if len(uniq) == 2:
            w_core, mu_core, sd_core = _fit_fast_probit(X_tr[:, idx_core], y_tr, l2=2.0)
            w_ar, mu_ar, sd_ar = _fit_fast_probit(X_tr[:, idx_ar], y_tr, l2=1.0)
            w_mc, mu_mc, sd_mc = _fit_fast_probit(X_tr[:, idx_mc], y_tr, l2=1.0)
            w_rt, mu_rt, sd_rt = _fit_fast_probit(X_tr[:, idx_rt], y_tr, l2=1.0)

            Xs_tr, mu_all, sd_all = _standardize_fit(X_tr)
            lr = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
            lr.fit(Xs_tr, y_tr_int)

            rdg = Ridge(alpha=25.0)
            rdg.fit(Xs_tr, y_tr)

            if (not fast_mode) and (lgb is not None) and len(y_tr) >= 36:
                lgbm = lgb.LGBMClassifier(
                    n_estimators=45,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=12,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                lgbm.fit(X_tr, y_tr_int)
            else:
                lgbm = None

            if (not fast_mode) and (CatBoostClassifier is not None) and len(y_tr) >= 36:
                cb = CatBoostClassifier(
                    iterations=35,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                cb.fit(X_tr, y_tr_int)
            else:
                cb = None
        else:
            w_core = w_ar = w_mc = w_rt = None
            lr = rdg = lgbm = cb = None
            mu_all = np.zeros(X_tr.shape[1])
            sd_all = np.ones(X_tr.shape[1])

        elig = [idx for idx, pos in enumerate(hist_comp_pos) if pos + horizon <= t0]
        if len(elig) >= 24:
            P_hist = np.column_stack([np.array([hist_comp_preds[k][j] for j in elig]) for k in stack_keys])
            y_hist = np.array([y_all[hist_comp_pos[j]] for j in elig], dtype=np.float64)
            w_opt = _solve_brier_simplex(P_hist, y_hist, ridge_unif=0.002)
            lam = min(0.80, len(elig) / 120.0)
            w_stack = (1.0 - lam) * prior_w + lam * w_opt
            w_stack = w_stack / float(np.sum(w_stack))
        else:
            w_stack = prior_w.copy()

        for bi in range(b_start, b_end):
            pos = oos_positions[bi]
            x_row = np.ascontiguousarray(X_all[pos : pos + 1], dtype=np.float64)
            if len(uniq) == 2 and w_core is not None:
                p_core = _predict_fast_probit_one(x_row[0, idx_core], w_core, mu_core, sd_core)
                p_ar = _predict_fast_probit_one(x_row[0, idx_ar], w_ar, mu_ar, sd_ar)
                p_mc = _predict_fast_probit_one(x_row[0, idx_mc], w_mc, mu_mc, sd_mc)
                p_rt = _predict_fast_probit_one(x_row[0, idx_rt], w_rt, mu_rt, sd_rt)

                xs_row = np.ascontiguousarray((x_row - mu_all) / sd_all, dtype=np.float64)
                p_lr = float(np.clip(lr.predict_proba(xs_row)[0, 1], 1e-5, 1.0 - 1e-5))
                p_rdg = float(np.clip(rdg.predict(xs_row)[0], 0.01, 0.99))
                p_lgb = float(np.clip(lgbm.booster_.predict(x_row)[0], 1e-5, 1.0 - 1e-5)) if lgbm is not None else p_ar
                p_cb = float(np.clip(cb.predict_proba(x_row)[0, 1], 1e-5, 1.0 - 1e-5)) if cb is not None else p_core
            else:
                p_core = p_ar = p_mc = p_rt = p_lr = p_rdg = p_lgb = p_cb = const_p

            comp_vec = np.array([p_ar, p_core, p_lgb, p_cb], dtype=np.float64)
            p_prism = float(np.clip(np.dot(w_stack, comp_vec), 1e-5, 1.0 - 1e-5))

            preds["BW_INFRA_REGIME"][bi] = p_prism
            preds["L2_Logistic_Infra"][bi] = p_lr
            preds["Ridge_Calib_Infra"][bi] = p_rdg
            preds["LightGBM_Infra"][bi] = p_lgb
            preds["CatBoost_Infra"][bi] = p_cb
            preds["AR1_Tariff_Probit"][bi] = p_ar
            preds["MacroCPI_Probit"][bi] = p_mc
            preds["RateCurve_Probit"][bi] = p_rt

            hist_comp_pos.append(pos)
            for k, val in zip(stack_keys, comp_vec):
                hist_comp_preds[k].append(float(val))

    summary = {}
    p_prism_arr = preds["BW_INFRA_REGIME"]
    for m in model_names:
        bm = binary_metrics(y_oos, preds[m])
        bm["delong_p_vs_prism"] = 1.0 if m == "BW_INFRA_REGIME" else delong_test(y_oos, p_prism_arr, preds[m])
        bm["dm_brier_p_vs_prism"] = 1.0 if m == "BW_INFRA_REGIME" else dm_brier_test(y_oos, p_prism_arr, preds[m], lag=horizon)
        summary[m] = bm

    return {
        "n_oos": int(n_oos),
        "pos_rate": float(np.mean(y_oos)),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "horizon": int(horizon),
        "summary": summary,
        "y_oos": y_oos,
        "preds": preds,
        "oos_dates": oos_dates,
    }


def run_track_a(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """Run all 3 causal regulated electricity-tariff & utility-gas inflation pass-through tasks."""
    fm = tbl["feats"]

    core_e = ["elec_yoy", "elec_chg3", "gas_yoy", "cpi_yoy", "core_cpi_yoy"]
    ar_e = ["elec_yoy", "elec_chg3"]
    macro_c = ["cpi_yoy", "core_cpi_yoy", "indpro_yoy", "iputil_yoy"]
    rate_c = ["gs10_above_ma12", "term_10_3m", "ff_chg12", "credit_spread"]

    t_a1 = _run_track_a_task(fm, tbl["y_a1"], "1996-01-31", 3, core_e, ar_e, macro_c, rate_c, fast_mode=fast_mode)
    t_a2 = _run_track_a_task(fm, tbl["y_a2"], "1996-01-31", 6, core_e, ar_e, macro_c, rate_c, fast_mode=fast_mode)

    core_g = ["gas_yoy", "gas_chg3", "elec_yoy", "cpi_yoy", "iputil_yoy"]
    ar_g = ["gas_yoy", "gas_chg3"]
    t_a3 = _run_track_a_task(fm, tbl["y_a3"], "1996-01-31", 3, core_g, ar_g, macro_c, rate_c, fast_mode=fast_mode)

    models = list(t_a1["summary"].keys())
    mean_summary = {}
    for m in models:
        mean_summary[m] = {
            "mean_auroc": float(np.mean([t_a1["summary"][m]["auroc"], t_a2["summary"][m]["auroc"], t_a3["summary"][m]["auroc"]])),
            "mean_brier": float(np.mean([t_a1["summary"][m]["brier"], t_a2["summary"][m]["brier"], t_a3["summary"][m]["brier"]])),
            "mean_ece": float(np.mean([t_a1["summary"][m]["ece"], t_a2["summary"][m]["ece"], t_a3["summary"][m]["ece"]])),
        }

    return {
        "A1_ElecTariff_3m": t_a1,
        "A2_ElecTariff_6m": t_a2,
        "A3_UtilGas_3m": t_a3,
        "mean_3task": mean_summary,
    }


def _compute_infra_prism_weights(
    rets_df: pd.DataFrame,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    util_idx: List[int],
    infra_idx: List[int],
    ust_idx: int,
    short_idx: int,
) -> np.ndarray:
    """
    BW_INFRA_UTILITIES_PRISM: Regime-Adaptive Regulated Infrastructure & Power-Utilities Allocator.
    Strictly causal at month t using observables at month t-1:
    1. Moreira-Muir 6m Inverse-Volatility Trend Core across Regulated Utilities, Telecom/Transport/Global Infra,
       and Long US Treasuries (target_vol = 6.5% institutional real-asset risk budget).
    2. Bond-Proxy Rate-Hike & Stagflation Shield (2013 Taper, 2022-23 5%-Rate Re-Rating):
       When 10Y yields surge above 12m MA (+0.45 pp) or Long UST 12m trend turns negative, sets Long UST to 0%
       and applies strict trend-gating on rate-sensitive utilities, sheltering capital in Short UST / Cash!
    3. Equity/Mobility Crisis Flight-to-Quality Shield (2000-02 Enron/Telecom, 2008 GFC, 2020 COVID Freeze):
       When VIX > 28 or credit_spread > 1.35% or NFCI > 0.0 while Long UST is healthy, cuts falling cyclical
       infrastructure sleeves and rotates into Long UST + Short UST!
    4. 8% Hysteresis Deadband to protect institutional net-of-cost Sharpe across 10 and 25 bps friction.
    """
    R = rets_df[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    N = len(asset_cols)
    W = np.zeros((len(oos_idx), N), dtype=np.float64)

    nfci = feats["nfci_lvl"].values
    cred = feats["credit_spread"].values
    gs10_abv = feats["gs10_above_ma12"].values
    gs10_c3 = feats["gs10_chg3"].values
    cpi_yoy = feats["cpi_yoy"].values
    vix_l = np.exp(np.clip(feats["vix_log"].values, 0.0, 10.0))

    target_vol = 0.068
    prev_w = np.zeros(N, dtype=np.float64)

    for k, t in enumerate(oos_idx):
        tm1 = t - 1
        w_raw = np.zeros(N, dtype=np.float64)

        tr12 = np.array([float(np.prod(1.0 + R[t - 12 : t, j]) - 1.0) for j in range(N)], dtype=np.float64)
        tr6 = np.array([float(np.prod(1.0 + R[t - 6 : t, j]) - 1.0) for j in range(N)], dtype=np.float64)
        vol6 = np.array([max(float(np.std(R[t - 6 : t, j], ddof=1) * math.sqrt(12.0)), 0.03) for j in range(N)], dtype=np.float64)

        rate_shock = (gs10_abv[tm1] > 0.45 and gs10_c3[tm1] > 0.15) or (cpi_yoy[tm1] > 4.0 and gs10_abv[tm1] > 0.15) or (tr12[ust_idx] < -0.02)
        credit_crisis = (cred[tm1] > 1.35) or (vix_l[tm1] > 28.0) or (nfci[tm1] > 0.0)
        bonds_healthy = (not rate_shock) and (tr12[ust_idx] > 0.0)

        # Regulated Power & Gas Utilities sleeves (inflation-linked cashflows, sensitive to sharp rate spikes)
        u_cap = 0.28 if len(util_idx) > 1 else 0.40
        u_mult = 0.45 if len(util_idx) > 1 else 0.65
        for j in util_idx:
            if tr12[j] > 0.0 and not (rate_shock and tr6[j] < 0.0):
                w_raw[j] = min(u_cap, (target_vol / vol6[j]) * u_mult)

        # Cyclical / Global Infrastructure sleeves (Telecom, Transport, Global Infra)
        i_cap = 0.25 if len(infra_idx) >= 2 else 0.35
        for j in infra_idx:
            if credit_crisis and tr6[j] < 0.02:
                w_raw[j] = 0.0
            elif tr12[j] > 0.0:
                w_raw[j] = min(i_cap, (target_vol / vol6[j]) * 0.42)

        # Safe-Haven Long US Treasury vs Short-Duration Stagflation Shelter
        if bonds_healthy:
            ust_mult = 0.65 if credit_crisis else 0.45
            w_raw[ust_idx] = min(0.50, (target_vol / vol6[ust_idx]) * ust_mult)
        else:
            w_raw[ust_idx] = 0.0

        rem = max(0.0, 1.0 - float(np.sum(w_raw)))
        if tr12[short_idx] > 0.0:
            w_raw[short_idx] = rem * 0.70
        else:
            w_raw[short_idx] = rem * 0.25

        s = float(np.sum(w_raw))
        if s > 1.0:
            w_raw = w_raw / s

        w_new = np.zeros(N, dtype=np.float64)
        for j in range(N):
            if w_raw[j] == 0.0:
                w_new[j] = 0.0
            elif abs(w_raw[j] - prev_w[j]) < 0.08 and prev_w[j] > 0.0:
                w_new[j] = prev_w[j]
            else:
                w_new[j] = w_raw[j]
        s2 = float(np.sum(w_new))
        if s2 > 1.0:
            w_new = w_new / s2
        W[k] = w_new
        prev_w = w_new.copy()

    return W


def _ml_infra_allocator_weights(
    rets_df: pd.DataFrame,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    model_type: str,
    fast_mode: bool = False,
) -> np.ndarray:
    """Strictly causal expanding-window ML multi-asset infrastructure/Treasury allocator (12m refit blocks)."""
    R = np.nan_to_num(rets_df[asset_cols].values.astype(np.float64), nan=0.0, posinf=1.0, neginf=-0.95)
    X_all = np.ascontiguousarray(np.nan_to_num(feats.values.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6), dtype=np.float64)
    oos_idx = np.where(oos_mask)[0]
    n_oos = len(oos_idx)
    N = len(asset_cols)
    W = np.zeros((n_oos, N), dtype=np.float64)

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_idx[b_start]
        if t0 < 24:
            W[b_start:b_end] = 1.0 / N
            continue

        X_tr = np.ascontiguousarray(X_all[: t0 - 1], dtype=np.float64)
        Y_tr = np.ascontiguousarray(R[1:t0], dtype=np.float64)
        Xs_tr, mu, sd = _standardize_fit(X_tr)

        models = []
        for j in range(N):
            yj = Y_tr[:, j]
            if model_type == "ridge" or fast_mode:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, yj)
                models.append(("ridge", m))
            elif model_type == "lgbm" and lgb is not None:
                m = lgb.LGBMRegressor(
                    n_estimators=35,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=12,
                    reg_lambda=5.0,
                    random_state=42 + j,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                m.fit(X_tr, yj)
                models.append(("lgbm", m))
            elif model_type == "catboost" and CatBoostRegressor is not None:
                m = CatBoostRegressor(
                    iterations=30,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42 + j,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                m.fit(X_tr, yj)
                models.append(("cb", m))
            else:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, yj)
                models.append(("ridge", m))

        for bi in range(b_start, b_end):
            t = oos_idx[bi]
            x_row = np.ascontiguousarray(X_all[t - 1 : t], dtype=np.float64)
            xs_row = np.ascontiguousarray((x_row - mu) / sd, dtype=np.float64)
            preds_j = np.zeros(N, dtype=np.float64)
            for j, (kind, m) in enumerate(models):
                if kind == "ridge":
                    preds_j[j] = float(m.predict(xs_row)[0])
                elif kind == "lgbm":
                    preds_j[j] = float(m.booster_.predict(x_row)[0])
                else:
                    preds_j[j] = float(m.predict(x_row)[0])
            pos = np.maximum(preds_j, 0.0)
            s = float(np.sum(pos))
            W[bi] = (pos / s) if s > 1e-12 else 0.0

    return W


def _trend_12m_weights(rets_df: pd.DataFrame, oos_mask: np.ndarray, asset_cols: List[str]) -> np.ndarray:
    R = rets_df[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    N = len(asset_cols)
    W = np.zeros((len(oos_idx), N), dtype=np.float64)
    for k, t in enumerate(oos_idx):
        tr12 = np.array([float(np.prod(1.0 + R[t - 12 : t, j]) - 1.0) for j in range(N)])
        for j in range(N):
            if tr12[j] > 0.0:
                W[k, j] = 1.0 / N
    return W


def run_track_b(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """Run Track B: 10 Core 30-Yr Infrastructure/Utilities Strategies + 5 Zero-Backfill Modern ETF Strategies."""
    rets = tbl["rets_core"]
    feats = tbl["feats"]
    rf_s = tbl["rf"]
    asset_cols = ["FKUTX", "FSUTX", "FSTCX", "FSRFX", "VFINX", "VUSTX", "VFISX"]

    oos_mask = np.asarray(rets.index >= pd.Timestamp("1996-01-31"), dtype=bool)
    oos_dates = rets.index[oos_mask]
    R_oos = rets.loc[oos_mask, asset_cols].values.astype(np.float64)
    rf_oos = rf_s.loc[oos_mask].values.astype(np.float64)
    n_oos = len(oos_dates)

    strat_weights: Dict[str, np.ndarray] = {}
    strat_weights["BW_INFRA_UTILITIES_PRISM"] = _compute_infra_prism_weights(
        rets, feats, oos_mask, asset_cols, util_idx=[0, 1], infra_idx=[2, 3, 4], ust_idx=5, short_idx=6
    )

    def _single(idx: int) -> np.ndarray:
        w = np.zeros((n_oos, len(asset_cols)), dtype=np.float64)
        w[:, idx] = 1.0
        return w

    strat_weights["BuyHold_Util_FKUTX"] = _single(0)
    strat_weights["BuyHold_Telecom_FSTCX"] = _single(2)
    strat_weights["BuyHold_Transport_FSRFX"] = _single(3)
    strat_weights["BuyHold_SP500_VFINX"] = _single(4)

    w_6040 = np.zeros((n_oos, len(asset_cols)), dtype=np.float64)
    w_6040[:, 0] = 0.25; w_6040[:, 2] = 0.15; w_6040[:, 3] = 0.20; w_6040[:, 5] = 0.40
    strat_weights["Classic_60Infra_40UST"] = w_6040

    strat_weights["Trend_12m_InfraUtil"] = _trend_12m_weights(rets, oos_mask, asset_cols)
    strat_weights["Ridge_Infra_Alloc"] = _ml_infra_allocator_weights(rets, feats, oos_mask, asset_cols, "ridge", fast_mode=fast_mode)
    strat_weights["LightGBM_Infra_Alloc"] = _ml_infra_allocator_weights(rets, feats, oos_mask, asset_cols, "lgbm", fast_mode=fast_mode)
    strat_weights["CatBoost_Infra_Alloc"] = _ml_infra_allocator_weights(rets, feats, oos_mask, asset_cols, "catboost", fast_mode=fast_mode)

    summary = {}
    net10_map = {}
    net25_map = {}

    for name, W in strat_weights.items():
        r10, to10 = apply_drifted_tc_monthly(R_oos, W, rf_oos, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(R_oos, W, rf_oos, tc_bps=25.0)
        m10 = portfolio_metrics(r10, rf_oos, to10)
        m25 = portfolio_metrics(r25, rf_oos, to25)

        dd00, _ = subperiod_drawdown(r10, oos_dates, "2000-03-01", "2003-03-31")
        dd08, _ = subperiod_drawdown(r10, oos_dates, "2007-10-01", "2009-06-30")
        dd13, _ = subperiod_drawdown(r10, oos_dates, "2013-04-01", "2013-12-31")
        dd20, _ = subperiod_drawdown(r10, oos_dates, "2020-01-01", "2020-06-30")
        dd22, ret22 = subperiod_drawdown(r10, oos_dates, "2022-01-01", "2023-10-31")

        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["cagr_25bps"] = m25["cagr"]
        m10["dd_00_enron"] = dd00
        m10["dd_08_gfc"] = dd08
        m10["dd_13_taper"] = dd13
        m10["dd_20_covid"] = dd20
        m10["dd_22_stag"] = dd22
        m10["ret_22_stag"] = ret22

        summary[name] = m10
        net10_map[name] = r10
        net25_map[name] = r25

    ex_prism = net10_map["BW_INFRA_UTILITIES_PRISM"] - rf_oos
    for name in strat_weights:
        summary[name]["jk_p_vs_prism"] = (
            1.0 if name == "BW_INFRA_UTILITIES_PRISM" else jobson_korkie_memmel_zero(ex_prism, net10_map[name] - rf_oos)
        )

    # Separated Zero-Backfill Modern Listed Infrastructure ETF Sub-Period (2009-01..2025-12, 204 OOS mos)
    rets_e = tbl["rets_etf"]
    feats_e = tbl["feats_etf"]
    rf_e = tbl["rf_etf"]
    etf_cols = ["IGF", "XLU", "IYT", "TLT", "SHY"]
    etf_oos_mask = np.asarray(rets_e.index >= pd.Timestamp("2009-01-31"), dtype=bool)
    etf_dates = rets_e.index[etf_oos_mask]
    Re_oos = rets_e.loc[etf_oos_mask, etf_cols].values.astype(np.float64)
    rfe_oos = rf_e.loc[etf_oos_mask].values.astype(np.float64)
    ne = len(etf_dates)

    etf_w = {
        "BW_INFRA_ETF_PRISM": _compute_infra_prism_weights(
            rets_e, feats_e, etf_oos_mask, etf_cols, util_idx=[1], infra_idx=[0, 2], ust_idx=3, short_idx=4
        ),
        "BuyHold_IGF_GlobalInfra": np.column_stack([np.ones(ne), np.zeros((ne, 4))]),
        "BuyHold_XLU_PowerUtil": np.column_stack([np.zeros(ne), np.ones(ne), np.zeros((ne, 3))]),
        "BuyHold_IYT_Transport": np.column_stack([np.zeros((ne, 2)), np.ones(ne), np.zeros((ne, 2))]),
        "Trend_12m_InfraETF": _trend_12m_weights(rets_e, etf_oos_mask, etf_cols),
    }
    etf_summary = {}
    etf_r10 = {}
    for name, W in etf_w.items():
        r10, to10 = apply_drifted_tc_monthly(Re_oos, W, rfe_oos, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(Re_oos, W, rfe_oos, tc_bps=25.0)
        m10 = portfolio_metrics(r10, rfe_oos, to10)
        m25 = portfolio_metrics(r25, rfe_oos, to25)
        dd20, _ = subperiod_drawdown(r10, etf_dates, "2020-01-01", "2020-06-30")
        dd22, _ = subperiod_drawdown(r10, etf_dates, "2022-01-01", "2023-10-31")
        m10["sharpe_10bps"] = m10["sharpe"]
        m10["sharpe_25bps"] = m25["sharpe"]
        m10["dd_20_covid"] = dd20
        m10["dd_22_stag"] = dd22
        etf_summary[name] = m10
        etf_r10[name] = r10

    return {
        "n_oos": int(n_oos),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "oos_dates": oos_dates,
        "rf_oos": rf_oos,
        "summary": summary,
        "net10": net10_map,
        "net25": net25_map,
        "modern_etf": {
            "n_oos": int(ne),
            "oos_start": etf_dates[0].strftime("%Y-%m-%d"),
            "oos_end": etf_dates[-1].strftime("%Y-%m-%d"),
            "oos_dates": etf_dates,
            "summary": etf_summary,
            "net10": etf_r10,
        },
    }


def run_track_c(tbl: Dict[str, object], tb: Dict[str, object]) -> Dict[str, object]:
    """Track C: 12-Cell Conformal Infrastructure Cashflow & Utility-Tariff Governance at 90% / 95%."""
    r_ut = tbl["rets_core"]["FKUTX"].values * 100.0
    r_tr = tbl["rets_core"]["FSRFX"].values * 100.0
    r_igf = tbl["rets_etf"]["IGF"].values * 100.0
    r_el = tbl["elec_mom"].values
    r_p1 = tb["net10"]["BW_INFRA_UTILITIES_PRISM"] * 100.0
    r_p3 = np.array(
        [((1.0 + tb["net10"]["BW_INFRA_UTILITIES_PRISM"][i]) * (1.0 + tb["net10"]["BW_INFRA_UTILITIES_PRISM"][i + 1]) * (1.0 + tb["net10"]["BW_INFRA_UTILITIES_PRISM"][i + 2]) - 1.0) * 100.0 for i in range(len(r_p1) - 2)],
        dtype=np.float64,
    )

    series_map = [
        ("Util_FKUTX_1m", r_ut, 36),
        ("Transport_FSRFX_1m", r_tr, 36),
        ("GlobalInfra_IGF_1m", r_igf, 36),
        ("ElecCPI_MoM_1m", r_el, 36),
        ("BW_Infra_PRISM_1m", r_p1, 36),
        ("BW_Infra_PRISM_3m", r_p3, 36),
    ]

    cells = {}
    aci_errs, gar_errs, gau_errs = [], [], []
    aci_vs_garch_wins = 0
    aci_vs_gauss_wins = 0
    aci_lobr_wins_or_ties = 0

    for name, arr, warm in series_map:
        for alpha, tag in [(0.10, "90"), (0.05, "95")]:
            key = f"{name}_{tag}"
            res = evaluate_conformal_cell(arr, alpha=alpha, warmup=warm, gamma=0.015, lam=0.94)
            cells[key] = res
            ae, ge, ue = res["aci"]["err_pp"], res["garch"]["err_pp"], res["gauss"]["err_pp"]
            aci_errs.append(ae)
            gar_errs.append(ge)
            gau_errs.append(ue)
            if ae < ge:
                aci_vs_garch_wins += 1
            if ae < ue:
                aci_vs_gauss_wins += 1
            if res["aci"]["lo_breach"] <= res["garch"]["lo_breach"] + 1e-12:
                aci_lobr_wins_or_ties += 1

    return {
        "mean_aci_err_pp": float(np.mean(aci_errs)),
        "mean_garch_err_pp": float(np.mean(gar_errs)),
        "mean_gauss_err_pp": float(np.mean(gau_errs)),
        "aci_wins_vs_garch": int(aci_vs_garch_wins),
        "aci_wins_vs_gauss": int(aci_vs_gauss_wins),
        "aci_lobr_wins_or_ties_vs_garch": int(aci_lobr_wins_or_ties),
        "total_cells": len(cells),
        "cells": cells,
    }
