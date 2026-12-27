"""
BW-INFRA-UTILITIES-PRISM: Publication-Grade 300-DPI 4-Panel Dashboard
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard() -> None:
    s = json.loads((RES_DIR / "bw_infra_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RES_DIR / "infra_oos.npz", allow_pickle=False)
    dates = pd.to_datetime(npz["track_b_dates"])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: 30-Yr Regulated Utilities & Infrastructure Wealth Path (Log Scale)
    ax = axes[0, 0]
    curves = [
        ("BW_INFRA_UTILITIES_PRISM", "BW-INFRA-PRISM", "#0b3c5d", 2.2, "-"),
        ("Classic_60Infra_40UST", "Classic 60/40 Infra/UST", "#6a3d9a", 1.25, "-."),
        ("BuyHold_Util_FKUTX", "Utilities (FKUTX)", "#1f78b4", 1.15, "--"),
        ("BuyHold_Transport_FSRFX", "Transport (FSRFX)", "#e67e22", 1.05, ":"),
        ("BuyHold_Telecom_FSTCX", "Telecom (FSTCX)", "#c0392b", 1.05, "-"),
    ]
    w_max = 1.0
    for key, lbl, col, lw, ls in curves:
        r = npz[f"tb_r10_{key}"]
        w = np.cumprod(1.0 + r)
        w_max = max(w_max, float(np.max(w)))
        d = s["track_b"]["summary"][key]
        ax.plot(dates, w, label=f"{lbl} (SR {d['sharpe_10bps']:+.2f}, DD {d['max_dd']*100:.0f}%)", color=col, lw=lw, ls=ls)

    ax.set_yscale("log")
    ax.set_ylim(0.55, max(25.0, w_max * 1.4))
    crises = [
        ("2000-03-01", "2003-03-31", "#f8d7da", "00-02\nEnron"),
        ("2007-10-01", "2009-06-30", "#fdebd0", "08\nGFC"),
        ("2013-04-01", "2013-12-31", "#ebdef0", "13\nTpr"),
        ("2020-01-01", "2020-06-30", "#fff3cd", "20\nCov"),
        ("2022-01-01", "2023-10-31", "#d6eaf8", "22-23\nRates"),
    ]
    for c0, c1, col, txt in crises:
        ax.axvspan(pd.Timestamp(c0), pd.Timestamp(c1), color=col, alpha=0.45, zorder=0)
        mid = pd.Timestamp(c0) + (pd.Timestamp(c1) - pd.Timestamp(c0)) / 2
        ax.text(mid, 0.60, txt, ha="center", va="bottom", fontsize=5.9, color="#333333", fontweight="bold")
    ax.set_title("A. Track B: 30-Yr Regulated Infra & Utilities Wealth (Log Scale)")
    ax.set_ylabel("Cumulative Growth of USD 1 (10 bps TC)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=6.3, framealpha=0.93)

    # Panel B: All 10 Infra/Utilities Allocators Ranked by Net Sharpe (10 bps)
    ax = axes[0, 1]
    tb_sorted = sorted(s["track_b"]["summary"].items(), key=lambda kv: kv[1]["sharpe_10bps"])
    names_b = [k.replace("_", " ") for k, _ in tb_sorted]
    srs = [v["sharpe_10bps"] for _, v in tb_sorted]
    colors_b = ["#0b3c5d" if k == "BW_INFRA_UTILITIES_PRISM" else "#5dade2" for k, _ in tb_sorted]
    yp = np.arange(len(names_b))
    ax.barh(yp, srs, color=colors_b, height=0.66)
    ax.axvline(0.0, color="#444444", lw=0.7)
    ax.set_yticks(yp)
    ax.set_yticklabels(names_b, fontsize=7.2)
    lo_x = min(0.0, min(srs) - 0.05)
    hi_x = max(srs) * 1.92
    for idx, (k, v) in enumerate(tb_sorted):
        fw = "bold" if k == "BW_INFRA_UTILITIES_PRISM" else "normal"
        txt = f" {v['sharpe_10bps']:+.3f} (DD {v['max_dd']*100:.1f}%, 22R {v['dd_22_stag']*100:.1f}%)"
        ax.text(max(0.0, v["sharpe_10bps"]) + 0.012, idx, txt, va="center", fontsize=6.2, fontweight=fw, color="#1a1a1a")
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("Annualized Net Sharpe Ratio (10 bps TC, 360 OOS Months)")
    ax.set_title("B. Track B: All 10 Infrastructure & Utilities Allocators (SR & 2022 DD)")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel C: Track A Regulated Utility Tariff & Gas Pass-Through AUROC
    ax = axes[1, 0]
    ta_mean = s["track_a"]["mean_3task"]
    ta_sorted = sorted(ta_mean.items(), key=lambda kv: kv[1]["mean_auroc"])
    names_a = [k.replace("_", " ") for k, _ in ta_sorted]
    a1_v = [s["track_a"]["tasks"]["A1_ElecTariff_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a2_v = [s["track_a"]["tasks"]["A2_ElecTariff_6m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a3_v = [s["track_a"]["tasks"]["A3_UtilGas_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    yp = np.arange(len(names_a))
    h = 0.25
    ax.barh(yp + h, a1_v, height=h, color="#0b3c5d", label="Elec Tariff (h=3m)")
    ax.barh(yp, a2_v, height=h, color="#2e86c1", label="Elec Tariff (h=6m)")
    ax.barh(yp - h, a3_v, height=h, color="#e67e22", label="Util Gas (h=3m)")
    ax.set_yticks(yp)
    ax.set_yticklabels(names_a, fontsize=7.4)
    for i, (k, _) in enumerate(ta_sorted):
        fw = "bold" if k == "BW_INFRA_REGIME" else "normal"
        ax.text(max(a1_v[i], a2_v[i], a3_v[i]) + 0.008, i, f"Mean {ta_mean[k]['mean_auroc']:.3f}", va="center", fontsize=6.6, fontweight=fw)
    ax.set_xlim(0.45, 1.09)
    ax.set_ylim(-0.6, len(names_a) + 0.35)
    ax.set_xlabel("Out-of-Sample AUROC (Strict +1m BLS/Fed/BEA Publication Lags)")
    ax.set_title("C. Track A: Regulated Electricity & Utility-Gas Pass-Through AUROC")
    ax.grid(True, axis="x", alpha=0.25, ls="--")
    ax.legend(loc="upper center", ncol=3, fontsize=6.1, framealpha=0.94, handlelength=1.4, columnspacing=0.8)

    # Panel D: Track C 12-Cell Conformal Infrastructure & Utility Error
    ax = axes[1, 1]
    cell_keys = list(s["track_c"]["cells"].keys())
    short_lbls = [
        k.replace("Util_FKUTX_1m_", "Util ")
        .replace("Transport_FSRFX_1m_", "Trns ")
        .replace("GlobalInfra_IGF_1m_", "IGF ")
        .replace("ElecCPI_MoM_1m_", "Elec ")
        .replace("BW_Infra_PRISM_1m_", "P1m ")
        .replace("BW_Infra_PRISM_3m_", "P3m ")
        + "%"
        for k in cell_keys
    ]
    aci_e = [s["track_c"]["cells"][k]["aci"]["err_pp"] for k in cell_keys]
    gar_e = [s["track_c"]["cells"][k]["garch"]["err_pp"] for k in cell_keys]
    gau_e = [s["track_c"]["cells"][k]["gauss"]["err_pp"] for k in cell_keys]
    x = np.arange(len(cell_keys))
    w_bar = 0.27
    ax.bar(x - w_bar, aci_e, width=w_bar, color="#0b3c5d", label=f"Multiplicative ACI (Mean {s['track_c']['mean_aci_err_pp']:.2f} pp)")
    ax.bar(x, gar_e, width=w_bar, color="#e67e22", label=f"GARCH-EWMA (Mean {s['track_c']['mean_garch_err_pp']:.2f} pp)")
    ax.bar(x + w_bar, gau_e, width=w_bar, color="#95a5a6", label=f"Static Gaussian (Mean {s['track_c']['mean_gauss_err_pp']:.2f} pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=32, ha="right", fontsize=6.6)
    max_y = max(max(aci_e), max(gar_e), max(gau_e))
    ax.set_ylim(0.0, max_y * 1.28)
    ax.set_ylabel("|Empirical Coverage - Nominal| (pp, Lower = Better)")
    ax.set_title("D. Track C: 12-Cell Infrastructure & Utility Conformal Error")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.94)

    drift_max = max(v["overall_max_drift"] for v in s["hostile_corruption"].values())
    fig.suptitle(
        "BW-INFRA-UTILITIES-PRISM: 34-Year Zero-Leakage Regulated Infrastructure, Power-Utilities & Tariff Benchmark\n"
        f"Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | Benchmark #28 | 28 Official Files | 360 OOS Mos | Dual Drift = {drift_max:.6e}",
        fontsize=10.1,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    out_path = RES_DIR / "bw_infra_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved dashboard -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_dashboard()
