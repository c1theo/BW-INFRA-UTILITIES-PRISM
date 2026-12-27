"""
BW-INFRA-UTILITIES-PRISM: Econometric, Regulated Infrastructure Portfolio & Conformal Risk Metrics
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    auroc = _roc_auc_exact(y.astype(np.int64), p)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == 9 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return {"auroc": auroc, "brier": brier, "logloss": logloss, "ece": float(ece)}


def delong_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s1 = np.asarray(p1, dtype=np.float64)
    s2 = np.asarray(p2, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)
    if m < 2 or n < 2:
        return 1.0

    def _placements(s: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        sp = s[pos_idx][:, None]
        sn = s[neg_idx][None, :]
        mat = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        v10 = np.mean(mat, axis=1)
        v01 = np.mean(mat, axis=0)
        return float(np.mean(v10)), v10, v01

    auc1, v10_1, v01_1 = _placements(s1)
    auc2, v10_2, v01_2 = _placements(s2)
    d10 = v10_1 - v10_2
    d01 = v01_1 - v01_2
    var = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    if var <= 1e-15:
        return 1.0
    z = (auc1 - auc2) / math.sqrt(var)
    return float(2.0 * norm.sf(abs(z)))


def dm_brier_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray, lag: int = 3) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    d = (np.asarray(p1, dtype=np.float64) - y) ** 2 - (np.asarray(p2, dtype=np.float64) - y) ** 2
    n = len(d)
    if n < 10:
        return 1.0
    d_bar = float(np.mean(d))
    dm = d - d_bar
    gamma0 = float(np.dot(dm, dm) / n)
    lrv = gamma0
    for k in range(1, min(lag + 1, n - 1)):
        wk = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(dm[k:], dm[:-k]) / n)
        lrv += 2.0 * wk * gk
    if lrv <= 1e-15:
        return 1.0
    stat = d_bar / math.sqrt(lrv / n)
    return float(2.0 * norm.sf(abs(stat)))


def apply_drifted_tc_monthly(
    asset_rets: np.ndarray,
    target_weights: np.ndarray,
    rf_monthly: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact post-drift monthly return with scalar-loop summation for bit-exact causal invariance."""
    R = np.asarray(asset_rets, dtype=np.float64)
    W = np.asarray(target_weights, dtype=np.float64)
    rf = np.asarray(rf_monthly, dtype=np.float64)
    T, N = W.shape
    tc_rate = tc_bps * 1e-4

    net_ret = np.zeros(T, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    prev_w = np.zeros(N, dtype=np.float64)
    prev_cash = 1.0

    for t in range(T):
        w_t = W[t]
        sum_w = 0.0
        for j in range(N):
            sum_w += float(w_t[j])
        cash_t = max(0.0, 1.0 - sum_w)

        to = 0.0
        for j in range(N):
            to += abs(float(w_t[j]) - float(prev_w[j]))
        to += abs(cash_t - prev_cash)
        to *= 0.5
        turnover[t] = to

        gross = cash_t * float(rf[t])
        for j in range(N):
            gross += float(w_t[j]) * float(R[t, j])

        net_r = gross - tc_rate * to
        net_ret[t] = net_r

        denom = max(1.0 + gross, 1e-8)
        for j in range(N):
            prev_w[j] = float(w_t[j]) * (1.0 + float(R[t, j])) / denom
        prev_cash = cash_t * (1.0 + float(rf[t])) / denom

    return net_ret, turnover


def portfolio_metrics(
    net_ret: np.ndarray,
    rf_monthly: np.ndarray,
    turnover: np.ndarray,
) -> Dict[str, float]:
    r = np.asarray(net_ret, dtype=np.float64)
    rf = np.asarray(rf_monthly, dtype=np.float64)
    ex = r - rf
    T = len(r)
    years = T / 12.0

    wealth = np.cumprod(1.0 + r)
    end_w = float(wealth[-1])
    cagr = float(end_w ** (1.0 / years) - 1.0) if end_w > 0 else -1.0
    vol = float(np.std(r, ddof=1) * math.sqrt(12.0))
    ex_vol = float(np.std(ex, ddof=1) * math.sqrt(12.0))
    sharpe = float((np.mean(ex) * 12.0) / ex_vol) if ex_vol > 1e-12 else 0.0

    down = np.minimum(ex, 0.0)
    down_std = float(math.sqrt(np.mean(down * down)) * math.sqrt(12.0))
    sortino = float((np.mean(ex) * 12.0) / down_std) if down_std > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    dd = wealth / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    q5 = float(np.quantile(r, 0.05))
    cvar95 = float(np.mean(r[r <= q5])) if np.any(r <= q5) else q5

    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd": max_dd,
        "cvar95": cvar95,
        "end_wealth": end_w,
        "ann_turnover": float(np.mean(turnover) * 12.0),
    }


def subperiod_drawdown(ret: np.ndarray, dates: pd.DatetimeIndex, d0: str, d1: str) -> Tuple[float, float]:
    m = np.asarray((dates >= pd.Timestamp(d0)) & (dates <= pd.Timestamp(d1)), dtype=bool)
    if not np.any(m):
        return 0.0, 0.0
    sub = np.asarray(ret, dtype=np.float64)[m]
    w = np.cumprod(1.0 + sub)
    pk = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    dd = float(np.min(w / pk - 1.0))
    tot = float(w[-1] - 1.0)
    return dd, tot


def jobson_korkie_memmel_zero(ex1: np.ndarray, ex2: np.ndarray) -> float:
    x = np.asarray(ex1, dtype=np.float64)
    y = np.asarray(ex2, dtype=np.float64)
    n = len(x)
    if n < 12:
        return 1.0
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, sy = float(np.std(x, ddof=1)), float(np.std(y, ddof=1))
    if sx < 1e-12 or sy < 1e-12:
        return 1.0
    rho = float(np.corrcoef(x, y)[0, 1])
    rho = max(-0.999, min(0.999, rho))
    sr1 = mx / sx
    sr2 = my / sy
    theta = (1.0 / n) * (
        2.0 * (1.0 - rho) + 0.5 * (sr1 * sr1 + sr2 * sr2 - 2.0 * sr1 * sr2 * rho * rho)
    )
    if theta <= 1e-15:
        return 1.0
    z = (sr1 - sr2) / math.sqrt(theta)
    return float(2.0 * norm.sf(abs(z)))


def evaluate_conformal_cell(
    series: np.ndarray,
    alpha: float = 0.10,
    warmup: int = 36,
    gamma: float = 0.015,
    lam: float = 0.94,
) -> Dict[str, object]:
    """Strictly causal 1-step Multiplicative Adaptive Conformal Inference (ACI) vs GARCH-EWMA vs Static Gaussian."""
    y = np.asarray(series, dtype=np.float64)
    T = len(y)
    n_eval = T - warmup
    nominal = 1.0 - alpha

    aci_lo = np.zeros(n_eval, dtype=np.float64)
    aci_hi = np.zeros(n_eval, dtype=np.float64)
    gar_lo = np.zeros(n_eval, dtype=np.float64)
    gar_hi = np.zeros(n_eval, dtype=np.float64)
    gau_lo = np.zeros(n_eval, dtype=np.float64)
    gau_hi = np.zeros(n_eval, dtype=np.float64)

    var_ewma = float(np.var(y[:warmup], ddof=1))
    if var_ewma < 1e-8:
        var_ewma = 1e-4

    warm_scores = []
    v_tmp = float(np.var(y[:12], ddof=1))
    if v_tmp < 1e-8:
        v_tmp = 1e-4
    for i in range(12, warmup):
        mu_i = float(np.mean(y[:i]))
        sd_i = math.sqrt(max(v_tmp, 1e-8))
        warm_scores.append(abs(float(y[i]) - mu_i) / sd_i)
        v_tmp = lam * v_tmp + (1.0 - lam) * ((float(y[i]) - mu_i) ** 2)

    alpha_t = alpha
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=8))
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    scores_hist = list(warm_scores)

    for k in range(n_eval):
        t = warmup + k
        hist = y[:t]
        mu_t = float(np.mean(hist))
        sd_ewma = math.sqrt(max(var_ewma, 1e-8))
        sd_stat = max(float(np.std(hist, ddof=1)), 1e-6)

        q_lvl = min(0.999, max(0.01, 1.0 - alpha_t))
        win_scores = scores_hist[-60:]
        q_aci = float(np.quantile(win_scores, q_lvl))

        aci_lo[k] = mu_t - q_aci * sd_ewma
        aci_hi[k] = mu_t + q_aci * sd_ewma

        gar_lo[k] = mu_t - t_crit * sd_ewma
        gar_hi[k] = mu_t + t_crit * sd_ewma

        gau_lo[k] = mu_t - z_crit * sd_stat
        gau_hi[k] = mu_t + z_crit * sd_stat

        y_t = float(y[t])
        err_t = 1.0 if (y_t < aci_lo[k] or y_t > aci_hi[k]) else 0.0
        alpha_t = min(0.50, max(0.002, alpha_t + gamma * (alpha - err_t)))

        sc = abs(y_t - mu_t) / sd_ewma
        scores_hist.append(sc)
        var_ewma = lam * var_ewma + (1.0 - lam) * ((y_t - mu_t) ** 2)

    y_eval = y[warmup:]

    def _stats(lo: np.ndarray, hi: np.ndarray) -> Dict[str, float]:
        cov = float(np.mean((y_eval >= lo) & (y_eval <= hi)))
        lo_br = float(np.mean(y_eval < lo))
        width = float(np.mean(hi - lo))
        winkler = float(
            np.mean(
                (hi - lo)
                + (2.0 / alpha) * np.maximum(lo - y_eval, 0.0)
                + (2.0 / alpha) * np.maximum(y_eval - hi, 0.0)
            )
        )
        return {
            "cov": cov,
            "err_pp": abs(cov - nominal) * 100.0,
            "lo_breach": lo_br,
            "width": width,
            "winkler": winkler,
        }

    return {
        "n_eval": int(n_eval),
        "nominal": float(nominal),
        "aci": _stats(aci_lo, aci_hi),
        "garch": _stats(gar_lo, gar_hi),
        "gauss": _stats(gau_lo, gau_hi),
        "aci_lo": aci_lo,
        "aci_hi": aci_hi,
        "y_eval": y_eval,
    }
