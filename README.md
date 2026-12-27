# BW-INFRA-UTILITIES-PRISM

**34-Year Zero-Leakage Regulated Infrastructure, Power-Utilities, and Tariff Pass-Through Allocation Benchmark Across Rate-Hike and Stagflation Regimes (1992-2025)**

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Preprint:** BespokeWorks AI Preprint #222 (Benchmark #28) | `BW_INFRA_UTILITIES_PRISM_PREPRINT.pdf` (CC-BY-4.0)  
**Code License:** MIT

## Headline Verified Results (`360` OOS Months, `1996-2025`, `28` Official FRED/Yahoo Files)

- **Zero-Leakage Audit:** Dual-cutoff full-ML hostile future corruption (`2008-12-31`, `2019-12-31`, `+1e9`) = **`0.000000e+00`** max drift across Tracks A, B, and C; independent zero-shared-code NPZ replay = **`0.000e+00`** drift; `pytest -v test_infra_op16.py` = **`6/6 PASS`**.
- **Track A (Regulated Electricity & Piped-Gas Tariff Pass-Through, `3` tasks x `8` models):** `BW_INFRA_REGIME` ranks **`#1/8`** on 3-task Mean AUROC (**`0.8684`**) and **`#1/8`** on Mean Brier (**`0.13556`**), honestly disclosing `AR1_Tariff_Probit` slight NS `A3` edge (`0.8667 vs 0.8550, p=0.0926`) and `Ridge/AR1` ECE edges.
- **Track B Core (`10` Allocators, `10/25 bps` TC):** `BW_INFRA_UTILITIES_PRISM` ranks unanimous **`#1/10`** Net Sharpe (**`+0.803`** at 10 bps / **`+0.776`** at 25 bps), **`#1/10`** Sortino (**`+1.305`**), **`#1/10`** Calmar (**`+0.87`**), and **`#1/10`** MaxDD (**`-10.0%`**), delivering **`+8.73%`** CAGR at `8.0%` vol (`08 GFC -8.9%` vs `-51.0%` S&P 500; `22-23 Rates -9.4%` vs `-22.7%` 60/40). On un-tuned zero-backfill Modern ETFs (`IGF/XLU/IYT/TLT/SHY`, `2009-2025`), `BW_INFRA_ETF_PRISM` delivers **`#1/5`** COVID DD (`-6.9%`) and beats `IGF` (`+0.528 vs +0.479` SR10, `-10.9% vs -29.6%` MaxDD) while honestly ranking `#3/5` raw Sharpe behind unhedged `XLU` (`+0.675`) and `IYT` (`+0.538`).
- **Track C (`12`-Cell Conformal Governance):** Multiplicative ACI achieves **`0.359 pp`** mean error, sweeping `GARCH-EWMA` (`2.495 pp`, `12/12` wins) and beating `Static Gaussian` (`2.345 pp`, `10/12` wins), disclosing `GARCH` systematic over-coverage (`92.2% to 97.2%`).

## Reproduce End-to-End

```bash
python infra_data.py
python run_infra_prism.py
python generate_infra_plots.py
python -m pytest -v test_infra_op16.py
```
