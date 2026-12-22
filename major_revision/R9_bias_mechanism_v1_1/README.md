# ASR Major Revision — R9 v1.1 Resume Repair: Bias mechanism and 2024–2025 distribution shift

**Purpose:** answer Major Comment 5 without retuning the accepted manuscript's frozen R4 model/controller. The original reported 2025 signed bias is +0.7732745 m/s (FDS) and +0.7872132 m/s (R4); RMSE is 3.0913681 and 3.0723462 m/s. These are reproduction targets, not new results.

## v1.1 repair

The v1.0 2025 archive path accidentally included an extra `predictions/` directory. At the same immutable source revision the actual paths are `.../predictions/dev_2024/month=MM/` and `.../confirmation_2025/month=MM/`. All 12 2025 manifests and parquet paths were checked. All 12 v1.0 2024 HF checkpoint receipts in `full_202711d62d3e` were recovered, migrated under a new contract after validating source hashes and monthly counts, and reproduced full-year 2024 RMSE 1.941827075059 and bias −0.034281399127413. The corrected actual January 2025 source path was exercised successfully with 867,014 rows (maximum archive reproduction error 1.02e−6 m/s). The new output folder is separate; v1.0 is not overwritten. No scientific algorithm or evaluation threshold changed.

## Run

Open `ASR_CYGNSS_R9_Bias_Mechanism_V1_1_Resume_Colab.ipynb` in Colab (CPU runtime), authorize a Colab Secret named `HF_TOKEN` with write access to `wuff-mann/ASR-CYGNSS-HGMM-Reproducibility`, and Run all. The default FULL mode reads all 24 monthly archives. PILOT reads January of both years and deliberately does not assert full-year targets. No Earthdata account or GPU is required. Do not change the frozen policy. Use the same notebook to resume after disconnection; completed monthly receipts are restored from HF under a contract-specific output prefix. Results and checkpoint receipts are published under `diagnostics/R9_bias_mechanism_v1.1/<mode>_<contract_id>/`; original archives are not overwritten. A final ZIP is downloaded; final HF commit ID is printed.

## Protocol and algebra

- Immutable HF source revision: `4c3dbe774406628dd2028c072b628a5a96d58655`. Row counts, SHA-256 hashes, matching keys and archive equivalence are checked before analysis. GMR was trained in 2021–2023; 2024 was used for policy selection (not an independent held-out test); 2025 is confirmation. No fitting occurs here.
- Original protocol: all 2024 development samples, 2025 after removing the earliest floor(5% of monthly samples). Harmonized protocol: additionally remove the same earliest 5% from 2024 using stable chronological order.
- Bias = prediction minus SMAP reference. For FDS f, raw frozen residual r, clipped c, lambda L, reliability shrink rho, nominal output is max(f+L*rho*c,0). The actual correction is the sum of r, c−r, (L−1)c, L(rho−1)c and the nonnegative floor effect.
- Wind bins: SMAP-reference and FDS (observable), plus FDS expert bins. Exact sample-weighted bin means and signed contributions, counts of clipping in either direction, raw and effective clipping effects, correction and RMSE/MAE are reported.
- Symmetric min/mid/max caps, swapped caps, no caps, and no reliability shrink are *diagnostic counterfactuals* on identical rows, retaining all other frozen settings. The original caps have positive cap ≥ negative cap, hence the original prediction is never smaller than any of the three symmetric alternatives. This mathematical direction does not establish the cause of the observed annual bias change; compare effect size and uncertainty.
- For a shift in the mean of X, decompose across wind bins using symmetric Kitagawa weights: composition Σ(p25−p24)(m25+m24)/2; within-bin Σ(p25+p24)(m25−m24)/2. Explicit non-overlap term for cells absent in one year. Decomposition for FDS, SMAP, expert, FDS×calendar-month and FDS×latitude bins is descriptive, not causal. Histogram JSD (base 2), TV, mean/std and missingness quantify covariate and residual shift. Sparse tails and daily-block 95% intervals must be interpreted cautiously; daily blocks do not account for all multi-day or spatial dependence.
- 2,000 paired UTC-day bootstrap replicates within each year; independent year draws for year-to-year differences. Intervals for RMSE change and signed correction use common rows. No target-year model selection or calibration.

## Results

- `reproduction_check.csv`, `source_audit.csv`, `status.json`: full-year validation gates and archive traceability.
- `bias_by_wind_bin.csv`, `monthly_bias.csv`: mean errors, RMSE, MAE, sample fractions, weighted bias changes.
- `controller_stage_decomposition.csv`, `asymmetric_clipping_by_wind_bin.csv`: signed stage and clipping contributions including counterfactual asymmetry.
- `counterfactual_metrics.csv`: original and diagnostic predictions (not model selection).
- `shift_decomposition.csv`, `shift_cells.csv`, `distribution_shift.csv`, `distribution_histograms.csv`: exact shift decomposition, histogram counts and shifts; missingness is reported separately from the finite-value JSD.
- `bias_bootstrap.csv`, `year_shift_bootstrap.csv`, `daily_sufficient_statistics.csv`: uncertainty and sufficient statistics.
- Two figures as PNG and PDF. The ZIP contains all result tables, figures, frozen policy and contract.

A local smoke test ran the complete analysis on real January 2024 and January 2025 archives (1,803,341 original rows). January 2024 nominal RMSE matched the frozen monthly selection score (1.8568599054493 m/s); the 2025 Jan reconstructed nominal predictions differed from the archived R4 output by at most 1.02e−6 m/s. Full-year output is not asserted until FULL runs finish and the actual annual targets pass.
