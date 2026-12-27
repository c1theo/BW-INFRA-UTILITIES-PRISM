"""
BW-INFRA-UTILITIES-PRISM: Official Verbatim FRED + Yahoo Regulated Infrastructure & Power-Utilities Data Fetcher
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FRED_SERIES = [
    "IPUTIL",          # Industrial Production: Electric & Gas Utilities (monthly, +1m Fed lag)
    "CUSR0000SEHF01",  # BLS CPI: Electricity (monthly, +1m BLS lag)
    "CUSR0000SEHF02",  # BLS CPI: Utility Piped Gas Service (monthly, +1m BLS lag)
    "CPIAUCSL",        # US Headline CPI (monthly, +1m BLS lag)
    "CPILFESL",        # US Core CPI (monthly, +1m BLS lag)
    "UNRATE",          # US Unemployment Rate (monthly, +1m BLS lag)
    "INDPRO",          # Industrial Production (monthly, +1m Fed lag)
    "PI",              # Personal Income (monthly, +1m BEA lag)
    "NFCI",            # Chicago Fed NFCI (weekly, 0m)
    "BAA",             # Moody's Baa Corporate Bond Yield (monthly, 0m)
    "AAA",             # Moody's Aaa Corporate Bond Yield (monthly, 0m)
    "GS10",            # 10-Year US Treasury Yield (monthly, 0m)
    "GS2",             # 2-Year US Treasury Yield (monthly, 0m)
    "TB3MS",           # 3-Month T-Bill Rate (monthly, 0m)
    "FEDFUNDS",        # Effective Fed Funds Rate (monthly, 0m)
    "VIXCLS",          # CBOE VIX (daily, 0m)
]

YAHOO_TICKERS = [
    # Core 34-Year Regulated Utilities, Telecom, Transport & Safe-Haven Funds (1992..2025)
    "FKUTX",  # Franklin Utilities Fund (since 1948)
    "FSUTX",  # Fidelity Select Utilities Portfolio (since 1981)
    "FSTCX",  # Fidelity Select Telecommunications Portfolio (since 1985)
    "FSRFX",  # Fidelity Select Transportation Portfolio (since 1986)
    "VFINX",  # Vanguard S&P 500 Index Fund (since 1976)
    "VUSTX",  # Vanguard Long-Term US Treasury Fund (since 1986)
    "VFISX",  # Vanguard Short-Term US Treasury Fund (since 1991-10)
    # Separated Zero-Backfill Modern Listed Infrastructure & Power ETFs (2008..2025)
    "IGF",    # iShares Global Infrastructure ETF (since 2007-12)
    "XLU",    # Utilities Select Sector SPDR ETF (since 1998-12)
    "IYT",    # iShares US Transportation ETF (since 2003-10)
    "TLT",    # iShares 20+ Year Treasury ETF (since 2002-07)
    "SHY",    # iShares 1-3 Year Treasury ETF (since 2002-07)
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_all() -> None:
    manifest = {"benchmark": "BW-INFRA-UTILITIES-PRISM", "files": {}}

    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        out = DATA_DIR / f"FRED_{sid}.csv"
        if not (out.exists() and out.stat().st_size > 200):
            subprocess.run(
                ["curl.exe", "-4", "-sSL", "--max-time", "30", "--retry", "3", url, "-o", str(out)],
                check=True,
            )
        df = pd.read_csv(out)
        c_date, c_val = df.columns[0], df.columns[1]
        vals = pd.to_numeric(df[c_val], errors="coerce").dropna()
        d0 = df.loc[vals.index[0], c_date]
        d1 = df.loc[vals.index[-1], c_date]
        print(f"FRED {sid:16s} | rows={len(vals):6d} | {d0} .. {d1} | {out.stat().st_size:8d} B", flush=True)
        manifest["files"][out.name] = {
            "source": "FRED",
            "series_id": sid,
            "url": url,
            "bytes": out.stat().st_size,
            "sha256": sha256_file(out),
            "first_valid": str(d0),
            "last_valid": str(d1),
        }

    for tk in YAHOO_TICKERS:
        out = DATA_DIR / f"YAHOO_{tk}.csv"
        if not (out.exists() and out.stat().st_size > 200):
            df = yf.download(tk, start="1989-01-01", end="2026-01-05", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            df.index.name = "Date"
            df.to_csv(out)
        else:
            df = pd.read_csv(out, index_col=0, parse_dates=True)
        d0 = df.index[0].strftime("%Y-%m-%d")
        d1 = df.index[-1].strftime("%Y-%m-%d")
        print(f"YF   {tk:16s} | rows={len(df):6d} | {d0} .. {d1} | {out.stat().st_size:8d} B", flush=True)
        manifest["files"][out.name] = {
            "source": "YahooFinance_AutoAdjusted",
            "ticker": tk,
            "bytes": out.stat().st_size,
            "sha256": sha256_file(out),
            "first_valid": d0,
            "last_valid": d1,
        }

    mpath = DATA_DIR / "manifest_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nPinned {len(manifest['files'])} official files -> {mpath}", flush=True)


if __name__ == "__main__":
    fetch_all()
