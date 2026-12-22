# R8 — CYGNSS–SMAP collocation-window sensitivity (Major Comment 4)

**Do not retrain or tune the submitted model.** R4 2021–2023 residual GMR and its 2024 frozen controller remain unchanged. Original source snapshot: `4c3dbe774406628dd2028c072b628a5a96d58655`. Original CYGNSS_L2_V3.2 and SMAP_JPL_L2B_SSS_CAP_V5, POCLOUD; QC=0 for SMAP; original CYGNSS QC, range correction gain >=3 dB, latitude ±40 deg. Eight spatial nearest candidates per CYGNSS observation, valid-window score (distance / D)^2 + (time offset / T)^2, identical to original support implementation. This is a sensitivity test of the original candidate-limited algorithm, not an exhaustive joint search.

## Run
Open `ASR_CYGNSS_R8_SMAP_Window_Sensitivity_Colab.ipynb`, choose CPU, supply Colab Secrets `HF_TOKEN`, `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`, run all. Default FULL means all twelve archived months and 36 predeclared raw-rematch dates; not an entire year of raw rematching. PILOT runs January archived month and January 7 only; not publication evidence. Same config and notebook resume same hash-namespaced HF checkpoints. Don't run concurrent notebooks writing the same HF repo. If package installation requests a restart, restart and run all again. No GPU needed.

## A. Archive filter (entire 2025 confirmation)
The source and R4 confirmation Parquet files are verified against original monthly manifest checksums. Join by exact row order after per-month earliest 5% exclusion; verify time, SMAP wind, PRN, incidence and FDS equality. Evaluate the existing selected pairs (25 km/60 min) and subset satisfying 15 km/30 min using the original frozen predictions. Reproduce original 10,153,673-row confirmation statistics. This stage is **filtering only**; the strict subset is not a new matched sample, and the original archive cannot add broad-window candidates.

## B. Actual raw rematching (36 dates)
Predeclared 7th, 15th and 23rd of every 2025 month (dates fixed before examining effects; chosen for temporal spread and to avoid excluded early-month anchors). Read one CYGNSS day and original three filename-date SMAP pool (previous/current/following day), match all windows from the same 8 nearest candidates:
- strict 15 km / 30 min;
- standard 25 km / 60 min;
- broad 50 km / 120 min.

Reproduce original storage precision (float32 features/wind) before applying the same frozen model. Audit standard-window identities using (CYGNSS time, source index, spacecraft) against archived original confirmation rows on that date: Jaccard >=0.995 and matching/ref/FDS/prediction agreement >=0.995 are predeclared review gates, not assertions that all raw days already match. Archive mismatch is visible and must be reviewed before claiming exact reproduction; no date or result is dropped. Source file names, sizes and SHA-256 in receipts. Nonfinite/out-of-domain FDS on raw broad matches counted explicitly. Raw sources removed only after durable local daily pair checkpoint; HF writes batch per month. 429 cooldown honors Retry-After.

## Report
Native sets: each window's own valid matches and SMAP-reference wind bins. Common sets: same CYGNSS IDs across all three windows; wind bins defined by standard reference, so sample composition is held constant, while SMAP references may differ. Quantify changes in reference assignments/mean absolute reference wind difference. Both use matched FDS and frozen model on exactly the same reference pairs. Compare absolute baseline RMSE shifts and change in paired improvement ΔRMSE (model−FDS) vs standard via synchronized UTC-day bootstrap (2,000). Bootstrap conditional on the observed dates, not proof about the whole raw year. Archive filter and true raw-rematch results are reported separately.

Output: window_sensitivity_metrics.csv, window_paired_bootstrap.csv, published_confirmation_reproduction.csv, standard_reproduction_daily.csv, raw_daily_coverage.csv, raw_reference_change_summary.csv, daily_sufficient_statistics.csv, raw_source_manifest.json, PDF/PNG plots and status. Wide raw pair Parquets (one row here per CYGNSS ID matched under broad window) and hashed JSON receipts are synchronized to HF. The original R4/R6/R7 paths are never overwritten. Result ZIP contains report tables and provenance, not the raw Earthdata granules or daily pair Parquets.
