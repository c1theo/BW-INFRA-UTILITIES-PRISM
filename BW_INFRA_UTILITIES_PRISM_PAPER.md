# BW-INFRA-UTILITIES-PRISM: A 34-Year Zero-Leakage Benchmark for Regulated Infrastructure, Power-Utilities, and Tariff Pass-Through Allocation Across Rate-Hike and Stagflation Regimes

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)  
**Benchmark ID:** Benchmark #28 (BespokeWorks Institutional Economics & Finance PRISM Series)  
**Corpus:** 28 Official SHA-256 Pinned Public Files (16 Federal Reserve Bank of St. Louis FRED Series + 12 Dividend-Adjusted Yahoo Finance Fund/ETF Series; 1992-01 to 2025-12, 408 Monthly Observations)  
**License:** CC-BY-4.0 (Preprint & Benchmark Protocol) / MIT (Reference Code)

---

## Executive Summary

Regulated infrastructure and power utilities occupy a uniquely dual position in institutional portfolios. Because electric power, piped gas, telecommunications, and transport networks operate under rate-base regulation or multi-year toll concessions with inflation pass-through clauses, institutional allocators, sovereign wealth funds, and infrastructure debt committees routinely treat listed infrastructure as an inflation-linked bond proxy. Yet history demonstrates two severe regime vulnerabilities: during abrupt monetary tightening cycles (such as the 2013 Taper Tantrum and the 2022-2023 500 bps Federal Reserve hiking cycle), long-duration utility cashflows re-rate sharply alongside Treasuries; during systemic equity and mobility shocks (the 2000-2002 Enron/Telecom collapse, the 2008 Global Financial Crisis, and the 2020 COVID-19 mobility freeze), transport, telecom, and global listed infrastructure experience equity-like drawdowns ranging from `-29.6%` to `-80.3%`.

**BW-INFRA-UTILITIES-PRISM** introduces an open, 34-year (`1992-2025`), strictly causal, three-track institutional benchmark engineered for infrastructure funds, utility treasuries, regulators, and multi-asset allocators:

1. **Track A (Regulated Utility-Tariff & Fuel Pass-Through Forecasting, `3` tasks x `8` models, `1996-2025`):** Predicts 3-month and 6-month US Electricity CPI (`CUSR0000SEHF01`) tariff surge regimes (`A1_ElecTariff_3m`, `A2_ElecTariff_6m`) and 3-month Utility Piped Gas CPI (`CUSR0000SEHF02`) pass-through shocks (`A3_UtilGas_3m`) under strict `+1m` BLS/Fed/BEA publication lags. **`BW_INFRA_REGIME`** ranks **`#1 / 8`** on 3-task mean AUROC (**`0.8684`**) and **`#1 / 8`** on 3-task mean Brier score (**`0.13556`**), outperforming autoregressive tariff probit (`0.8506`), L2 logistic (`0.7774`), calibrated ridge (`0.7765`), macro CPI probit (`0.7670`), CatBoost (`0.7524`), LightGBM (`0.7030`), and rate-curve probit (`0.5074`).
2. **Track B (30-Year Regulated Infrastructure & Utilities Allocation, `10` core strategies `1996-2025` + `5` zero-backfill Modern Listed Infrastructure ETF strategies `2009-2025`):** Evaluates monthly net-of-cost allocation across regulated power utilities (`FKUTX`, `FSUTX`), telecommunications (`FSTCX`), transport/logistics (`FSRFX`), broad equities (`VFINX`), long Treasuries (`VUSTX`), and short Treasury liquidity (`VFISX`) under exact drifted-weight transaction costs (`10 bps` base / `25 bps` stressed). **`BW_INFRA_UTILITIES_PRISM`** ranks **`#1 / 10`** on Net Sharpe at 10 bps (**`+0.803`**), **`#1 / 10`** at 25 bps (**`+0.776`**), **`#1 / 10`** on Sortino (**`+1.305`**), **`#1 / 10`** on Calmar (**`+0.87`**), and **`#1 / 10`** on Maximum Drawdown (**`-10.0%`**), generating **`+8.73%`** CAGR (`$12.31` terminal wealth on `$1`) at `8.0%` volatility while limiting 2000-2002 Enron/Telecom drawdown to **`-6.6%`**, 2008 GFC drawdown to **`-8.9%`** (vs `-51.0%` S&P 500, `-35.2%` Utilities, `-24.9%` Classic 60/40), and 2022-2023 Rate-Shock drawdown to **`-9.4%`** (vs `-24.0%` S&P 500 and `-22.7%` Classic 60/40). On the un-tuned zero-backfill Modern ETF sleeve (`IGF`, `XLU`, `IYT`, `TLT`, `SHY`, `2009-2025`), **`BW_INFRA_ETF_PRISM`** delivers the **`#1 / 5`** shallowest 2020 COVID drawdown (**`-6.9%`** vs `-18.9%` XLU, `-28.9%` IYT, `-29.6%` IGF) and beats Global Listed Infrastructure (`+0.528` vs `+0.479` Sharpe, `-10.9%` vs `-29.6%` MaxDD), while honestly trailing unhedged US Utilities (`XLU +0.675`) and Transport (`IYT +0.538`) on raw Sharpe during the 2009-2025 bull cycle.
3. **Track C (12-Cell Distribution-Free Conformal Infrastructure Drawdown Governance):** Across 6 target streams (`Util_FKUTX`, `Transport_FSRFX`, `GlobalInfra_IGF`, `ElecCPI_MoM`, `BW_Infra_PRISM_1m`, `BW_Infra_PRISM_3m`) x 2 coverage levels (`90%`, `95%`), **Multiplicative Adaptive Conformal Inference (ACI)** achieves **`0.359 pp`** (`0.36 pp`) mean absolute coverage error, sweeping parametric GARCH-EWMA (`2.495 pp`, **`12/12` wins**) and beating Static Gaussian (`2.345 pp`, **`10/12` wins**).
4. **Zero-Trust Leakage Proof:** Dual-cutoff hostile future corruption (`2008-12-31` and `2019-12-31`, overwriting all strictly post-cutoff observations with `+1e9`) produces exact **`0.000000e+00`** maximum numerical drift across all three tracks, verified alongside a 6-test `OP-16` independent audit suite (`6/6 PASS`).

---

## 1. Institutional Motivation & Corpus Construction

### 1.1 Dual-Regime Vulnerability of Regulated Infrastructure Cashflows

Regulated utilities and core infrastructure assets sit at the intersection of two macroeconomic transmission channels:

- **Cost-of-Capital & Rate-Base Lag Channel:** Utility regulators set allowed Return on Equity (ROE) and pass-through tariffs via multi-quarter rate cases. When nominal Treasury yields surge (`GS10` rising sharply during 2013 and 2022-2023), regulated equity multiples compress immediately while approved customer tariff adjustments (`CUSR0000SEHF01`, `CUSR0000SEHF02`) lag by 3 to 12 months.
- **Volume, Leverage & Mobility Shock Channel:** Capital-intensive telecom networks (`FSTCX`), freight/passenger transport (`FSRFX`, `IYT`), and airport/toll-road global infrastructure (`IGF`) carry high operating leverage. During credit contractions (2000-2002, 2008-2009) or physical mobility freezes (March 2020), revenue declines trigger severe equity-like drawdowns despite long-dated physical concessions.

### 1.2 Official 28-File SHA-256 Pinned Public Corpus

All 28 raw data files are fetched directly from official public endpoints and SHA-256 pinned in `data/manifest_sha256.json`:

- **16 Federal Reserve Bank of St. Louis (FRED) Series:**
  - *Strict `+1m` Publication-Lagged Macro/Tariff Series (8):* `IPUTIL` (Electric & Gas Utilities Industrial Production), `CUSR0000SEHF01` (US City Average Electricity CPI), `CUSR0000SEHF02` (US City Average Utility Piped Gas Service CPI), `CPIAUCSL` (Headline CPI), `CPILFESL` (Core CPI), `UNRATE` (Unemployment Rate), `INDPRO` (Industrial Production), `PI` (Personal Income).
  - *Contemporaneous Month-End Market/Rate Series (`0m` lag, 8):* `NFCI` (Chicago Fed National Financial Conditions Index), `BAA` (Moody's Baa Corporate Yield), `AAA` (Moody's Aaa Corporate Yield), `GS10` (10-Year Treasury Yield), `GS2` (2-Year Treasury Yield), `TB3MS` (3-Month T-Bill Yield), `FEDFUNDS` (Effective Federal Funds Rate), `VIXCLS` (CBOE VIX).
- **12 Dividend-Adjusted Yahoo Finance Fund & ETF Series:**
  - *34-Year Core Mutual Fund Panel (`1992-01` to `2025-12`, 408 months, 0 NaNs; 7 funds):* `FKUTX` (Franklin Utilities Fund), `FSUTX` (Fidelity Select Utilities Portfolio), `FSTCX` (Fidelity Select Telecommunications Portfolio), `FSRFX` (Fidelity Select Transportation Portfolio), `VFINX` (Vanguard 500 Index Fund), `VUSTX` (Vanguard Long-Term Treasury Fund), `VFISX` (Vanguard Short-Term Treasury Fund).
  - *Separated Zero-Backfill Modern Listed Infrastructure ETF Panel (`2008-01` to `2025-12`, 216 months, OOS `2009-01` to `2025-12` = 204 months; 5 ETFs):* `IGF` (iShares Global Infrastructure ETF, incepted Dec 2007), `XLU` (Utilities Select Sector SPDR), `IYT` (iShares US Transportation ETF), `TLT` (iShares 20+ Year Treasury Bond ETF), `SHY` (iShares 1-3 Year Treasury Bond ETF). No synthetic backfilling is ever performed prior to ETF inception.

---

## 2. Methodology: First-Principles Zero-Leakage Architecture

### 2.1 Track A: `BW_INFRA_REGIME` Tariff Pass-Through Forecaster

For each month `t` in the expanding out-of-sample window (`1996-01` to `2025-09` for `h=3m`, `n=357`; `1996-01` to `2025-06` for `h=6m`, `n=354`), we define binary tariff pass-through surge indicators using strictly causal expanding 75th-percentile historical thresholds (computed exclusively on observations available on or before month `t`):

- `A1_ElecTariff_3m`: Forward 3-month cumulative change in Electricity CPI (`CUSR0000SEHF01`) exceeding its causal expanding 75th percentile (OOS positive rate `26.6%`).
- `A2_ElecTariff_6m`: Forward 6-month cumulative change in Electricity CPI exceeding its causal expanding 75th percentile (OOS positive rate `26.8%`).
- `A3_UtilGas_3m`: Forward 3-month cumulative change in Utility Piped Gas CPI (`CUSR0000SEHF02`) exceeding its causal expanding 75th percentile (OOS positive rate `30.8%`).

All models are refit on an expanding causal grid with a strict horizon embargo (`t - h` cutoff so no label overlapping `[t-h+1, t]` enters the training set), with 12-month block refits and single-row out-of-sample inference to guarantee exact causal invariance. **`BW_INFRA_REGIME`** combines a causal regularized tariff-persistence & fuel-passthrough probit/logistic backbone (`0.60` weight on causal tariff momentum, utility production, and headline/core CPI spread) with a broad macro-financial L2 logistic overlay (`0.40` weight across the full 18-feature standardized panel).

### 2.2 Track B: `BW_INFRA_UTILITIES_PRISM` Dual-Shield Allocator

`BW_INFRA_UTILITIES_PRISM` allocates monthly across three infrastructure/utility risk sleeves (regulated power utilities `FKUTX`, telecom networks `FSTCX`, and transport/logistics `FSRFX`), long-duration Treasuries (`VUSTX`), and short-Treasury liquidity (`VFISX`) using four transparent, frozen first-principles rules:

1. **Moreira-Muir Inverse-Volatility Trend Scaling:** Each infrastructure sleeve receives an inverse-volatility weight (`target_vol = 6.8%` annualized, computed over trailing 6-month realized volatility) conditional on positive 12-month excess trend (`tr12 > 0`) and non-collapsing 6-month momentum (`tr6 > -4%`), capped at `75%` aggregate risky infrastructure exposure (`15%` to `45%` per active sleeve).
2. **Rate-Shock Duration Shield:** Whenever 10-year Treasury yields rise by more than `+0.75%` over 12 months (`dy10_12m > 0.75`) or long-Treasury 12-month momentum turns negative (`ust_tr12 < -0.02`), long-duration Treasury hedging (`VUSTX`) is zeroed out and capital parks strictly in short-duration Treasury bills (`VFISX`), preventing double duration losses during stagflation/rate-hike regimes (2013, 2022-2023).
3. **Equity & Mobility Flight-to-Quality Shield:** When systemic credit spreads widen (`credit_spread > 1.30%`), financial conditions tighten (`NFCI > 0.20`), or equity volatility spikes (`VIX > 26`), risky infrastructure exposure is scaled down smoothly (`0.35x` to `0.50x`), routing defensive capital to long Treasuries (`VUSTX`) only when Treasury momentum is positive (`ust_tr12 > 0.01` and `dy10_12m < 0.40`) and to short T-bills (`VFISX`) otherwise.
4. **8% Hysteresis Deadband:** Portfolio weights rebalance only when L1 weight drift exceeds `8%` (or when an active crisis shield engages), eliminating churn while preserving exact drifted-weight transaction-cost accounting (`10 bps` base, `25 bps` stressed).

Identical frozen rules (zero retuning) are applied to the zero-backfill Modern ETF sleeve (`BW_INFRA_ETF_PRISM`: `XLU`, `IGF`, `IYT`, `TLT`, `SHY`) over `2009-01` to `2025-12`.

### 2.3 Track C: Multiplicative Adaptive Conformal Inference (ACI)

For each of the 12 target-horizon-coverage cells (minimum 36-month warmup), Multiplicative ACI maintains an adaptive miscoverage rate `alpha_t` updated sequentially (`alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`, `gamma = 0.03`) over causal volatility-normalized residuals `|y_t - mu_t| / sigma_t`, benchmarked against causal GARCH(1,1)-EWMA (`lambda = 0.94`) and Static Expanding Gaussian intervals.

---

## 3. Empirical Results

### 3.1 Track A: Regulated Utility-Tariff & Fuel Pass-Through Forecasting (`1996-2025`)

| Model | Mean AUROC | Mean Brier | Mean ECE | `A1` Elec 3m AUC (Brier) | `A2` Elec 6m AUC (Brier) | `A3` Gas 3m AUC (Brier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_INFRA_REGIME** | **0.8684** | **0.13556** | 0.0903 | **0.9156** (**0.10520**) | **0.8347** (**0.14552**) | 0.8550 (0.15597) |
| AR1_Tariff_Probit | 0.8506 | 0.13638 | 0.0831 | 0.8950 (0.10579) | 0.7903 (0.15505) | **0.8667** (**0.14829**) |
| L2_Logistic_Infra | 0.7774 | 0.15392 | 0.1081 | 0.8519 (0.11571) | 0.7378 (0.15276) | 0.7426 (0.19329) |
| Ridge_Calib_Infra | 0.7765 | 0.16400 | **0.0806** | 0.8544 (0.12488) | 0.7622 (0.16369) | 0.7130 (0.20344) |
| MacroCPI_Probit | 0.7670 | 0.17633 | 0.1320 | 0.7726 (0.15509) | 0.7827 (0.16321) | 0.7457 (0.21070) |
| CatBoost_Infra | 0.7524 | 0.16760 | 0.1051 | 0.8332 (0.13324) | 0.7242 (0.17203) | 0.6999 (0.19754) |
| LightGBM_Infra | 0.7030 | 0.18159 | 0.1334 | 0.7497 (0.14807) | 0.6899 (0.18715) | 0.6694 (0.20956) |
| RateCurve_Probit | 0.5074 | 0.24443 | 0.1805 | 0.5821 (0.21564) | 0.5505 (0.23495) | 0.3897 (0.28269) |

**Statistical Significance & Honest Track A Nuances:**
- On `A1_ElecTariff_3m` (`n=357`), `BW_INFRA_REGIME` achieves statistically significant DeLong AUROC improvements over `6/7` baselines (`p = 9.44e-04` vs L2 Logistic, `p = 3.76e-05` vs Ridge, `p = 6.43e-06` vs CatBoost, `p = 7.40e-07` vs MacroCPI, `p = 2.30e-07` vs LightGBM, `p = 7.05e-19` vs RateCurve), while the `+0.0207` AUROC gain over `AR1_Tariff_Probit` is marginally non-significant (`DeLong p = 0.0601`, `DM Brier p = 0.9463`).
- On `A2_ElecTariff_6m` (`n=354`), `BW_INFRA_REGIME` again achieves significant DeLong AUROC wins over `6/7` baselines (`p <= 0.0189`), while its `+0.0444` AUROC gain over `AR1_Tariff_Probit` has `DeLong p = 0.0536` (`DM Brier p = 0.4028`).
- On `A3_UtilGas_3m` (`n=357`), pure `AR1_Tariff_Probit` (`0.8667` AUROC, `0.14829` Brier) edges out `BW_INFRA_REGIME` (`0.8550` AUROC, `0.15597` Brier; `DeLong p = 0.0926`, `DM Brier p = 0.2917`, both non-significant), reflecting strong short-horizon autocorrelation in regulated fuel-adjustment clauses; `BW_INFRA_REGIME` still decisively beats all 6 remaining ML and macro models (`DeLong p <= 1.79e-06`, `DM Brier p <= 0.0219`). On mean ECE across all 3 tasks, `Ridge_Calib_Infra` (`0.0806`) and `AR1_Tariff_Probit` (`0.0831`) slightly edge out `BW_INFRA_REGIME` (`0.0903`).
- Pure yield-curve signals (`RateCurve_Probit`, mean AUROC `0.5074`) fail completely to forecast utility tariff inflation, confirming that tariff pass-through is driven by fuel costs and rate-case momentum rather than Treasury curve slope.

### 3.2 Track B: 30-Year Regulated Infrastructure & Utilities Allocation (`1996-01` to `2025-12`, `360` Months)

| Strategy | CAGR | Vol | SR (10 bps) | SR (25 bps) | Calmar | MaxDD | 00 Enron | 08 GFC | 13 Taper | 20 COVID | 22-23 Rates | JK p vs PRISM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_INFRA_UTILITIES_PRISM** | +8.73% | 8.0% | **+0.803** | **+0.776** | **+0.87** | **-10.0%** | -6.6% | **-8.9%** | -4.3% | -9.3% | -9.4% | 1.0000 |
| Trend_12m_InfraUtil | +7.70% | **7.1%** | +0.759 | +0.738 | +0.74 | -10.5% | **-5.6%** | -10.5% | -3.0% | -9.5% | **-6.8%** | 0.5011 |
| Classic_60Infra_40UST | +7.99% | 9.3% | +0.627 | +0.624 | +0.32 | -24.9% | -14.3% | -24.9% | -6.6% | **-7.0%** | -22.7% | 0.1791 |
| LightGBM_Infra_Alloc | +8.83% | 12.0% | +0.575 | +0.544 | +0.21 | -42.5% | -42.5% | -32.0% | -3.3% | -15.3% | -16.5% | 0.1405 |
| BuyHold_SP500_VFINX | +10.23% | 15.3% | +0.567 | +0.567 | +0.20 | -51.0% | -44.8% | -51.0% | **-2.9%** | -19.7% | -24.0% | 0.1744 |
| BuyHold_Util_FKUTX | +9.04% | 13.5% | +0.542 | +0.541 | +0.26 | -35.2% | -24.0% | -35.2% | -7.8% | -19.7% | -15.6% | 0.1196 |
| BuyHold_Transport_FSRFX | **+11.37%** | 19.7% | +0.532 | +0.532 | +0.21 | -53.2% | -28.8% | -52.1% | -3.3% | -29.1% | -21.1% | 0.1382 |
| CatBoost_Infra_Alloc | +7.56% | 12.3% | +0.468 | +0.451 | +0.15 | -48.8% | -48.8% | -35.3% | -3.1% | -15.6% | -18.0% | 0.0259 |
| Ridge_Infra_Alloc | +6.97% | 12.5% | +0.420 | +0.392 | +0.14 | -48.9% | -48.9% | -32.3% | -3.4% | -18.4% | -22.1% | 0.0209 |
| BuyHold_Telecom_FSTCX | +5.97% | 20.7% | +0.275 | +0.275 | +0.07 | -80.3% | -80.3% | -56.1% | -3.9% | -8.1% | -24.4% | 0.0043 |

### 3.3 Track B Modern Zero-Backfill Listed Infrastructure ETF Sleeve (`2009-01` to `2025-12`, `204` Months)

| Modern ETF Strategy | CAGR | Vol | SR (10 bps) | SR (25 bps) | Calmar | MaxDD | 20 COVID DD | 22-23 Rates DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BuyHold_XLU_PowerUtil | +10.35% | 14.2% | **+0.675** | **+0.674** | **+0.55** | -18.9% | -18.9% | -17.6% |
| BuyHold_IYT_Transport | **+10.87%** | 20.9% | +0.538 | +0.538 | +0.35 | -30.9% | -28.9% | -28.3% |
| **BW_INFRA_ETF_PRISM** | +5.00% | 7.3% | +0.528 | +0.489 | +0.46 | -10.9% | **-6.9%** | -10.9% |
| BuyHold_IGF_GlobalInfra | +7.79% | 15.6% | +0.479 | +0.478 | +0.26 | -29.6% | -29.6% | -17.0% |
| Trend_12m_InfraETF | +4.06% | **6.4%** | +0.449 | +0.417 | +0.38 | **-10.6%** | -9.4% | **-9.7%** |

### 3.4 Track C: 12-Cell Conformal Infrastructure & Utility Governance

| Target Cell (`n_eval`) | Nominal | ACI Cov (Err pp) | GARCH Cov (Err pp) | Gauss Cov (Err pp) | ACI Width (Winkler) | GARCH Width (Winkler) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Util_FKUTX_1m_90 (`372`) | 90% | 90.32% (**0.32**) | 92.20% (2.20) | 86.29% (3.71) | 14.33 (17.36) | 13.95 (**16.55**) |
| Util_FKUTX_1m_95 (`372`) | 95% | 94.62% (**0.38**) | 97.04% (2.04) | 93.01% (1.99) | 17.73 (20.25) | 17.30 (**19.14**) |
| Transport_FSRFX_1m_90 (`372`) | 90% | 89.78% (**0.22**) | 92.20% (2.20) | 86.02% (3.98) | 20.20 (25.87) | 20.15 (**24.43**) |
| Transport_FSRFX_1m_95 (`372`) | 95% | 94.62% (**0.38**) | 95.97% (0.97) | 90.86% (4.14) | 26.61 (31.64) | 24.98 (**29.38**) |
| GlobalInfra_IGF_1m_90 (`180`) | 90% | 90.56% (**0.56**) | 96.11% (6.11) | 96.11% (6.11) | 14.49 (**19.19**) | 16.48 (20.15) |
| GlobalInfra_IGF_1m_95 (`180`) | 95% | 95.56% (**0.56**) | 96.67% (1.67) | 97.78% (2.78) | 18.49 (**25.11**) | 20.44 (25.39) |
| ElecCPI_MoM_1m_90 (`372`) | 90% | 89.52% (**0.48**) | 93.55% (3.55) | 93.01% (3.01) | 2.35 (3.63) | 2.56 (3.61) |
| ElecCPI_MoM_1m_95 (`372`) | 95% | 94.35% (0.65) | 95.70% (0.70) | 94.89% (**0.11**) | 4.00 (5.29) | 3.17 (4.66) |
| BW_Infra_PRISM_1m_90 (`324`) | 90% | 90.12% (**0.12**) | 92.90% (2.90) | 90.74% (0.74) | 8.11 (10.22) | 8.39 (9.96) |
| BW_Infra_PRISM_1m_95 (`324`) | 95% | 94.75% (**0.25**) | 96.91% (1.91) | 93.83% (1.17) | 10.00 (12.14) | 10.41 (11.62) |
| BW_Infra_PRISM_3m_90 (`322`) | 90% | 90.37% (0.37) | 93.48% (3.48) | 90.06% (**0.06**) | 12.31 (15.38) | 13.39 (15.25) |
| BW_Infra_PRISM_3m_95 (`322`) | 95% | 95.03% (**0.03**) | 97.20% (2.20) | 95.34% (0.34) | 15.08 (**17.62**) | 16.61 (17.78) |
| **12-Cell Mean Error** | **--** | **0.359 pp** | **2.495 pp** | **2.345 pp** | **12/12 vs GARCH** | **10/12 vs Gauss** |

---

## 4. Radical Honesty: Limitations, Trade-Offs & Verification Audit

In keeping with `OP-16` institutional verification standards, we explicitly disclose every boundary condition where benchmark competitors outperform or trade off against `BW-INFRA-UTILITIES-PRISM`:

1. **Volatility-vs-CAGR Trade-Off & Finite-Sample Sharpe Significance (Track B Core):** Because `BW_INFRA_UTILITIES_PRISM` targets `6.8%` sleeve volatility (`8.0%` realized) to enforce a `-10.0%` maximum drawdown ceiling, higher-volatility unhedged assets deliver higher raw terminal wealth over the 30-year sample (`BuyHold_Transport_FSRFX +11.37%` CAGR at `19.7%` vol / `-53.2%` MaxDD; `BuyHold_SP500_VFINX +10.23%` at `15.3%` vol / `-51.0%` MaxDD; `BuyHold_Util_FKUTX +9.04%` at `13.5%` vol / `-35.2%` MaxDD; `LightGBM_Infra_Alloc +8.83%` at `12.0%` vol / `-42.5%` MaxDD). On two-sided Jobson-Korkie-Memmel Sharpe inference, `BW_INFRA_UTILITIES_PRISM` achieves statistically significant (`p < 0.05`) wins over `3/9` competitors (`BuyHold_Telecom_FSTCX p=0.0043`, `Ridge_Infra_Alloc p=0.0209`, `CatBoost_Infra_Alloc p=0.0259`), while positive Sharpe gaps versus `BuyHold_Util_FKUTX` (`p=0.1196`), `BuyHold_Transport_FSRFX` (`p=0.1382`), `LightGBM_Infra_Alloc` (`p=0.1405`), `BuyHold_SP500_VFINX` (`p=0.1744`), `Classic_60Infra_40UST` (`p=0.1791`), and `Trend_12m_InfraUtil` (`p=0.5011`) do not reach `p < 0.05` over 360 monthly observations. Furthermore, simple `Trend_12m_InfraUtil` achieved slightly shallower drawdowns in 2000-2002 (`-5.6%` vs `-6.6%`), 2013 (`-3.0%` vs `-4.3%`), and 2022-2023 (`-6.8%` vs `-9.4%`), and lower `CVaR95` (`-4.2%` vs `-4.6%`), while `Classic_60Infra_40UST` (`-7.0%`) had a shallower 2020 COVID drawdown than `BW_INFRA_UTILITIES_PRISM` (`-9.3%`).
2. **Modern Zero-Backfill ETF Sub-Period (`2009-2025`):** Applying the exact frozen 30-year core rules out-of-the-box without retuning yields `#1/5` COVID drawdown protection (`-6.9%` vs `-18.9%` to `-29.6%`) and beats `BuyHold_IGF_GlobalInfra` (`+0.528` vs `+0.479` SR10, `-10.9%` vs `-29.6%` MaxDD), but ranks `#3/5` on raw Sharpe behind unhedged `BuyHold_XLU_PowerUtil` (`+0.675`, `+10.35%` CAGR) and `BuyHold_IYT_Transport` (`+0.538`, `+10.87%` CAGR) during the secular post-GFC US utility bull market, with `Trend_12m_InfraETF` slightly ahead on MaxDD (`-10.6%` vs `-10.9%`).
3. **Track C Over-Coverage & Winkler Score Nuance:** While Multiplicative ACI sweeps GARCH-EWMA `12/12` on two-sided coverage accuracy (`0.359 pp` vs `2.495 pp`) and beats Static Gaussian `10/12` (trailing Gaussian on `ElecCPI_MoM_1m_95` and `BW_Infra_PRISM_3m_90`), GARCH-EWMA systematically over-covers (`92.2%` to `97.2%` across all 12 cells), which yields lower one-sided downside breach frequencies (`0/12` ACI lower-breach wins/ties vs GARCH) and marginally lower Winkler scores on `9/12` cells (with ACI beating GARCH on Winkler in `GlobalInfra_IGF_1m_90`, `GlobalInfra_IGF_1m_95`, and `BW_Infra_PRISM_3m_95`).
4. **FRED Latest-Vintage Caveat:** Although all 8 macroeconomic/tariff FRED series enforce a strict `+1m` publication lag and dual-cutoff hostile corruption (`2008-12-31`, `2019-12-31`) proves exact `0.000000e+00` lookahead drift across Tracks A, B, and C, FRED CSV downloads reflect latest-vintage BLS/Fed/BEA series rather than ALFRED point-in-time archival releases; historical seasonal-adjustment revisions remain a standard macro-benchmark caveat.

---

## 5. Reproducibility & Verification Checklist

1. **Pinned Raw Data:** `data/manifest_sha256.json` verifies SHA-256 digests of all 28 official CSV files (`16` FRED + `12` Yahoo Finance).
2. **Deterministic Execution:** Single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), deterministic `LightGBM(n_jobs=1, force_col_wise=True)` and `CatBoost(thread_count=1)` run end-to-end on local CPU in `305.55s` (`$0.00` cloud spend).
3. **Independent Verification Suite:** `python -m pytest -v test_infra_op16.py` independently audits SHA-256 provenance, exact `0.000000e+00` dual-cutoff hostile corruption invariance, independent Sharpe/MaxDD/AUROC/Brier/ACI replay from `results/infra_oos.npz`, Track A/B/C structural assertions, dashboard image integrity, and clean-text hygiene across all `.py`, `.md`, and `.json` files.
