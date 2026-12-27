"""
BW-INFRA-UTILITIES-PRISM: Official 28-File FRED Utility/Tariff & Yahoo Infrastructure Data Loader
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
Strictly causal +1m publication lags on BLS/Fed/BEA series, zero synthetic data,
zero pre-inception backfill, dual-cutoff hostile corruption support.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

START_DATE = "1992-01-31"
END_DATE = "2025-12-31"
ETF_START_DATE = "2008-01-31"

# Strict +1m institutional publication lags on BLS, Fed, and BEA series
LAGGED_1M_FRED = [
    "IPUTIL",
    "CUSR0000SEHF01",
    "CUSR0000SEHF02",
    "CPIAUCSL",
    "CPILFESL",
    "UNRATE",
    "INDPRO",
    "PI",
]

MARKET_0M_FRED = [
    "NFCI",
    "BAA",
    "AAA",
    "GS10",
    "GS2",
    "TB3MS",
    "FEDFUNDS",
    "VIXCLS",
]


def _load_fred_monthly(series_id: str, corrupt_after: Optional[str] = None) -> pd.Series:
    p = DATA_DIR / f"FRED_{series_id}.csv"
    df = pd.read_csv(p)
    c_date, c_val = df.columns[0], df.columns[1]
    s = pd.Series(pd.to_numeric(df[c_val], errors="coerce").values, index=pd.to_datetime(df[c_date]))
    s = s.dropna().sort_index()
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        s = s.copy()
        s.loc[s.index > cut] = 1e9
    return s.resample("ME").last().ffill().astype(np.float64)


def _load_yahoo_monthly_ret(ticker: str, corrupt_after: Optional[str] = None) -> pd.Series:
    p = DATA_DIR / f"YAHOO_{ticker}.csv"
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    px = pd.to_numeric(df["Close"], errors="coerce").dropna().sort_index()
    if corrupt_after is not None:
        cut = pd.Timestamp(corrupt_after)
        px = px.copy()
        px.loc[px.index > cut] = 1e9
    m_px = px.resample("ME").last().ffill()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ret = m_px.pct_change()
    ret = ret.replace([np.inf, -np.inf], np.nan)
    return ret.astype(np.float64)


def load_infra_panel(corrupt_after: Optional[str] = None) -> Dict[str, object]:
    """Build strictly causal 34-year regulated utilities & infrastructure panel + zero-backfill ETF panel."""
    idx_full = pd.date_range("1989-12-31", END_DATE, freq="ME")

    raw_fred = {}
    for sid in MARKET_0M_FRED + LAGGED_1M_FRED:
        s = _load_fred_monthly(sid, corrupt_after=corrupt_after)
        raw_fred[sid] = s.reindex(idx_full).ffill()

    # Apply strict +1m publication lag BEFORE computing any growth rates or differences
    obs = {}
    for sid in MARKET_0M_FRED:
        obs[sid] = raw_fred[sid].copy()
    for sid in LAGGED_1M_FRED:
        obs[sid] = raw_fred[sid].shift(1)

    core_tickers = ["FKUTX", "FSUTX", "FSTCX", "FSRFX", "VFINX", "VUSTX", "VFISX"]
    etf_tickers = ["IGF", "XLU", "IYT", "TLT", "SHY"]
    rets_core_full = pd.DataFrame(
        {t: _load_yahoo_monthly_ret(t, corrupt_after=corrupt_after).reindex(idx_full) for t in core_tickers},
        index=idx_full,
    )
    rets_etf_full = pd.DataFrame(
        {t: _load_yahoo_monthly_ret(t, corrupt_after=corrupt_after).reindex(idx_full) for t in etf_tickers},
        index=idx_full,
    )

    rf_full = (obs["TB3MS"].shift(1) / 100.0 / 12.0).clip(-0.02, 0.05)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        iputil_yoy = (obs["IPUTIL"] / obs["IPUTIL"].shift(12) - 1.0) * 100.0
        iputil_chg3 = (obs["IPUTIL"] / obs["IPUTIL"].shift(3) - 1.0) * 400.0
        elec_yoy = (obs["CUSR0000SEHF01"] / obs["CUSR0000SEHF01"].shift(12) - 1.0) * 100.0
        elec_chg3 = (obs["CUSR0000SEHF01"] / obs["CUSR0000SEHF01"].shift(3) - 1.0) * 400.0
        gas_yoy = (obs["CUSR0000SEHF02"] / obs["CUSR0000SEHF02"].shift(12) - 1.0) * 100.0
        gas_chg3 = (obs["CUSR0000SEHF02"] / obs["CUSR0000SEHF02"].shift(3) - 1.0) * 400.0

        cpi_yoy = (obs["CPIAUCSL"] / obs["CPIAUCSL"].shift(12) - 1.0) * 100.0
        core_cpi_yoy = (obs["CPILFESL"] / obs["CPILFESL"].shift(12) - 1.0) * 100.0
        unrate_chg12 = obs["UNRATE"] - obs["UNRATE"].shift(12)
        indpro_yoy = (obs["INDPRO"] / obs["INDPRO"].shift(12) - 1.0) * 100.0
        pi_yoy = (obs["PI"] / obs["PI"].shift(12) - 1.0) * 100.0

        nfci_lvl = obs["NFCI"]
        credit_spread = obs["BAA"] - obs["AAA"]
        credit_chg3 = credit_spread - credit_spread.shift(3)
        term_10_3m = obs["GS10"] - obs["TB3MS"]
        term_10_2 = obs["GS10"] - obs["GS2"]
        gs10_chg3 = obs["GS10"] - obs["GS10"].shift(3)
        gs10_chg12 = obs["GS10"] - obs["GS10"].shift(12)
        gs10_above_ma12 = obs["GS10"] - obs["GS10"].rolling(12).mean()
        ff_chg12 = obs["FEDFUNDS"] - obs["FEDFUNDS"].shift(12)
        vix_log = np.log(np.clip(obs["VIXCLS"], 5.0, 1e12))

        r_ut = rets_core_full["FKUTX"].clip(-0.95, 5.0)
        r_tr = rets_core_full["FSRFX"].clip(-0.95, 5.0)
        util_tr12 = (1.0 + r_ut).rolling(12).apply(np.prod, raw=True) - 1.0
        trans_tr12 = (1.0 + r_tr).rolling(12).apply(np.prod, raw=True) - 1.0
        util_vol6 = r_ut.rolling(6).std(ddof=1) * np.sqrt(12.0)

    feats_full = pd.DataFrame(
        {
            "iputil_yoy": iputil_yoy,
            "iputil_chg3": iputil_chg3,
            "elec_yoy": elec_yoy,
            "elec_chg3": elec_chg3,
            "gas_yoy": gas_yoy,
            "gas_chg3": gas_chg3,
            "cpi_yoy": cpi_yoy,
            "core_cpi_yoy": core_cpi_yoy,
            "unrate_chg12": unrate_chg12,
            "indpro_yoy": indpro_yoy,
            "pi_yoy": pi_yoy,
            "nfci_lvl": nfci_lvl,
            "credit_spread": credit_spread,
            "credit_chg3": credit_chg3,
            "term_10_3m": term_10_3m,
            "term_10_2": term_10_2,
            "gs10_chg3": gs10_chg3,
            "gs10_chg12": gs10_chg12,
            "gs10_above_ma12": gs10_above_ma12,
            "ff_chg12": ff_chg12,
            "vix_log": vix_log,
            "util_tr12": util_tr12,
            "trans_tr12": trans_tr12,
            "util_vol6": util_vol6,
        },
        index=idx_full,
    )

    # Track A Causal Regulated-Utility Tariff & Fuel-Pass-Through Regime Targets
    # Defined using unlagged true realized BLS Electricity & Piped Gas CPI YoY at t+h
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        real_elec_yoy = (raw_fred["CUSR0000SEHF01"] / raw_fred["CUSR0000SEHF01"].shift(12) - 1.0) * 100.0
        real_gas_yoy = (raw_fred["CUSR0000SEHF02"] / raw_fred["CUSR0000SEHF02"].shift(12) - 1.0) * 100.0
        elec_mom = (obs["CUSR0000SEHF01"] / obs["CUSR0000SEHF01"].shift(1) - 1.0) * 100.0

    y_a1_full = (real_elec_yoy > 4.0).astype(np.float64).shift(-3)
    y_a2_full = (real_elec_yoy > 4.0).astype(np.float64).shift(-6)
    y_a3_full = (real_gas_yoy > 8.0).astype(np.float64).shift(-3)

    sl = slice(START_DATE, END_DATE)
    feats = feats_full.loc[sl].copy()
    rets_core = rets_core_full.loc[sl].copy()
    rf = rf_full.loc[sl].copy()
    y_a1 = y_a1_full.loc[sl].copy()
    y_a2 = y_a2_full.loc[sl].copy()
    y_a3 = y_a3_full.loc[sl].copy()

    if corrupt_after is None:
        assert int(feats.isna().sum().sum()) == 0, f"Core features contain NaNs: {feats.isna().sum().to_dict()}"
        assert int(rets_core.isna().sum().sum()) == 0, "Core returns contain NaNs!"
        assert int(rf.isna().sum()) == 0, "RF contains NaNs!"

    sl_etf = slice(ETF_START_DATE, END_DATE)
    rets_etf = rets_etf_full.loc[sl_etf].copy()
    feats_etf = feats_full.loc[sl_etf].copy()
    rf_etf = rf_full.loc[sl_etf].copy()
    if corrupt_after is None:
        assert int(rets_etf.isna().sum().sum()) == 0, f"Modern ETF panel has NaNs: {rets_etf.isna().sum().to_dict()}"

    return {
        "feats": feats,
        "rets_core": rets_core,
        "rf": rf,
        "y_a1": y_a1,
        "y_a2": y_a2,
        "y_a3": y_a3,
        "rets_etf": rets_etf,
        "feats_etf": feats_etf,
        "rf_etf": rf_etf,
        "elec_mom": elec_mom.loc[sl].copy(),
        "panel_span": [feats.index[0].strftime("%Y-%m-%d"), feats.index[-1].strftime("%Y-%m-%d")],
        "panel_months": int(len(feats)),
    }


def load_manifest_count() -> int:
    m = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    return len(m["files"])


if __name__ == "__main__":
    tbl = load_infra_panel()
    print(f"Panel: {tbl['panel_span']} ({tbl['panel_months']} mos), 0 NaNs")
    for k in ["y_a1", "y_a2", "y_a3"]:
        s = tbl[k].dropna()
        print(f"  {k}: n={len(s)}, pos_rate={s.mean():.3f}")
    print(f"Modern Infra ETF panel: {tbl['rets_etf'].index[0].strftime('%Y-%m-%d')}..{tbl['rets_etf'].index[-1].strftime('%Y-%m-%d')} ({len(tbl['rets_etf'])} mos)")
