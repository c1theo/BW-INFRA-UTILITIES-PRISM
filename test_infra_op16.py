"""
BW-INFRA-UTILITIES-PRISM: OP-16 Zero-Trust Verification Suite (6 Automated Gates)
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
Strictly generic regexes ONLY; scans ALL *.py, *.md, *.json for dashes, handles, and local paths.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from infra_data import LAGGED_1M_FRED, load_infra_panel
from infra_engine import run_track_a, run_track_b, run_track_c
from run_infra_prism import run_dual_cutoff_hostile_corruption

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_1_manifest_sha256_and_zero_backfill():
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == 28, f"Expected 28 official files, got {len(files)}"
    for fname, meta in files.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing pinned file: {fname}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"Byte mismatch on {fname}"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch on {fname}"

    tbl = load_infra_panel()
    assert tbl["panel_months"] == 408
    assert tbl["panel_span"] == ["1992-01-31", "2025-12-31"]
    assert int(tbl["feats"].isna().sum().sum()) == 0
    assert int(tbl["rets_core"].isna().sum().sum()) == 0
    # Zero pre-inception backfill on Global Infrastructure ETF IGF (incepted Dec 2007)
    igf_raw = pd.read_csv(DATA_DIR / "YAHOO_IGF.csv", index_col=0, parse_dates=True)
    assert igf_raw.index[0] >= pd.Timestamp("2007-12-01")
    assert tbl["rets_etf"].index[0] >= pd.Timestamp("2008-01-01")
    assert int(tbl["rets_etf"].isna().sum().sum()) == 0


def test_2_independent_zero_shared_code_npz_replay():
    s = json.loads((RES_DIR / "bw_infra_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RES_DIR / "infra_oos.npz", allow_pickle=False)

    for tk in ["A1_ElecTariff_3m", "A2_ElecTariff_6m", "A3_UtilGas_3m"]:
        y = npz[f"ta_{tk}_y"].astype(np.float64)
        for m, stats in s["track_a"]["tasks"][tk]["summary"].items():
            p = np.clip(npz[f"ta_{tk}_p_{m}"].astype(np.float64), 1e-6, 1.0 - 1e-6)
            pos = p[y == 1.0]
            neg = p[y == 0.0]
            diff = pos[:, None] - neg[None, :]
            auc = float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))
            br = float(np.mean((p - y) ** 2))
            assert abs(auc - stats["auroc"]) < 1e-12, f"AUROC drift on {tk}/{m}"
            assert abs(br - stats["brier"]) < 1e-12, f"Brier drift on {tk}/{m}"

    rf = npz["track_b_rf"].astype(np.float64)
    T = len(rf)
    yrs = T / 12.0
    for m, stats in s["track_b"]["summary"].items():
        r10 = npz[f"tb_r10_{m}"].astype(np.float64)
        ex = r10 - rf
        w = np.cumprod(1.0 + r10)
        cagr = float(w[-1] ** (1.0 / yrs) - 1.0)
        sr10 = float((np.mean(ex) * 12.0) / (np.std(ex, ddof=1) * math.sqrt(12.0)))
        pk = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
        mdd = float(np.min(w / pk - 1.0))
        assert abs(cagr - stats["cagr"]) < 1e-12, f"CAGR drift on {m}"
        assert abs(sr10 - stats["sharpe_10bps"]) < 1e-12, f"SR10 drift on {m}"
        assert abs(mdd - stats["max_dd"]) < 1e-12, f"MaxDD drift on {m}"

    errs = []
    for k, cell in s["track_c"]["cells"].items():
        yv = npz[f"tc_{k}_y"]
        lo = npz[f"tc_{k}_lo"]
        hi = npz[f"tc_{k}_hi"]
        cov = float(np.mean((yv >= lo) & (yv <= hi)))
        err_pp = abs(cov - cell["nominal"]) * 100.0
        assert abs(cov - cell["aci"]["cov"]) < 1e-12, f"Cov drift on {k}"
        errs.append(err_pp)
    assert abs(float(np.mean(errs)) - s["track_c"]["mean_aci_err_pp"]) < 1e-12


def test_3_live_dual_cutoff_hostile_corruption():
    tbl = load_infra_panel()
    ta = run_track_a(tbl, fast_mode=True)
    tb = run_track_b(tbl, fast_mode=True)
    tc = run_track_c(tbl, tb)
    hc = run_dual_cutoff_hostile_corruption(ta, tb, tc, cutoffs=("2010-12-31", "2020-12-31"), fast_mode=True)
    for cut, d in hc.items():
        assert d["overall_max_drift"] == 0.0, f"Hostile corruption leaked at {cut}: {d}"

    s = json.loads((RES_DIR / "bw_infra_prism_summary.json").read_text(encoding="utf-8"))
    for cut, d in s["hostile_corruption"].items():
        assert d["overall_max_drift"] == 0.0, f"Persisted full-ML drift != 0 at {cut}: {d}"


def test_4_shuffled_null_permutation_sanity():
    tbl = load_infra_panel()
    rng = np.random.default_rng(12345)
    y_shuf = tbl["y_a1"].copy()
    valid = y_shuf.dropna().index
    y_shuf.loc[valid] = rng.permutation(y_shuf.loc[valid].values)
    tbl_null = dict(tbl)
    tbl_null["y_a1"] = y_shuf
    ta_null = run_track_a(tbl_null, fast_mode=True)
    auc_null = ta_null["A1_ElecTariff_3m"]["summary"]["BW_INFRA_REGIME"]["auroc"]
    assert 0.35 <= auc_null <= 0.65, f"Shuffled-null AUROC out of chance band: {auc_null}"


def test_5_ast_no_banned_imports_and_realtime_lags():
    for py_path in ROOT.glob("*.py"):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower(), f"Banned import in {py_path.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert "tabpfn" not in mod, f"Banned import-from in {py_path.name}"

    tbl = load_infra_panel()
    for sid in ["IPUTIL", "CUSR0000SEHF01", "CUSR0000SEHF02", "CPIAUCSL", "UNRATE"]:
        assert sid in LAGGED_1M_FRED
    df_el = pd.read_csv(DATA_DIR / "FRED_CUSR0000SEHF01.csv")
    s_raw = pd.Series(pd.to_numeric(df_el.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df_el.iloc[:, 0])).dropna()
    m_raw = s_raw.resample("ME").last().ffill()
    yoy_raw = (m_raw / m_raw.shift(12) - 1.0) * 100.0
    # At 2022-08-31, strict +1m lagged elec_yoy must equal raw Electricity CPI YoY at 2022-07-31
    assert abs(float(tbl["feats"].loc["2022-08-31", "elec_yoy"]) - float(yoy_raw.loc["2022-07-31"])) < 1e-12


def test_6_public_hygiene_and_summary_integrity():
    dash_re = re.compile(r"[\u2013\u2014]")
    local_path_re = re.compile(r"(?:[A-Za-z]:\\Users\\|/home/[A-Za-z0-9_.-]+/)")
    handle_re = re.compile(r"@[A-Za-z0-9_-]+")

    scan_paths = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list(ROOT.glob("*.json"))
        + list(DATA_DIR.glob("*.json"))
        + list(RES_DIR.glob("*.json"))
    )
    for fp in scan_paths:
        txt = fp.read_text(encoding="utf-8")
        assert not dash_re.search(txt), f"Em/en dash detected in {fp.name}"
        assert not local_path_re.search(txt), f"Local user path detected in {fp.name}"
        if fp.suffix.lower() in {".md", ".json"}:
            assert not handle_re.search(txt), f"Handle detected in {fp.name}"

    assert (RES_DIR / "bw_infra_prism_dashboard.png").stat().st_size > 100_000
    assert (ROOT / "BW_INFRA_UTILITIES_PRISM_PAPER.md").exists()
