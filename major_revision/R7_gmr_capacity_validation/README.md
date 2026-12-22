# R7 — GMR capacity sensitivity and retrospective systematic justification
ASR major revision, Major Comment 2. The submitted R4 model is preserved. No data after 2023 enter the capacity fitting/CV; the original 2024 controller is fixed for all alternatives. The 2025 reference and R6 in situ evaluation are performed **after** diagnostic candidate choices are locked.

## Run
Open `ASR_CYGNSS_R7_GMR_Capacity_Colab.ipynb`, enable Colab secret `HF_TOKEN` (dataset write permission), run all. CPU is sufficient. Default FULL, `EVAL_CAP=0` evaluates all 12 original R4 confirmation months. No Earthdata login. Same mode, cap and thread count resume the same HF checkpoint prefix. Do not run two notebooks writing this repo concurrently. First installation may require a runtime restart if a conflicting package was imported earlier. PILOT is only a pipeline check; its scores must not be used in a revision.

## Frozen inputs and comparison
Source revision `4c3dbe774406628dd2028c072b628a5a96d58655`. 1.3 million balanced 2021–2023 rows; R4's exact seeded sampling reconstructed using one sequential default_rng(20260804), 120k per E0–E3 and 180k for E4. The script verifies sample counts and feature/target scaler moments against the frozen experts. Training residual: SMAP minus FDS. Nine covariates and one residual, full covariance, regularization 1e-5, 250 max EM iterations, one K-means initialization, original expert-specific seeds. Model fitting on exactly the same sampled rows for half/double; the nominal full model is the original serialized expert, not a retrained approximate replacement. BIC computed on the standardized joint feature–residual training vectors; only compare within an expert on common data. Three predeclared candidate sizes per regime, not a global search.
- Half: [8,12,16,24,32]
- Nominal: [16,24,32,48,64]
- Double: [32,48,64,96,128]
- Forward CV 2021→2022 and 2021–2022→2023. CV computational budget: common 30k rows per low/middle expert and 45k for E4 (training), 30k maximum validation rows per expert/fold; independent training-only scalers. Pooled residual RMSE for CV capacity choice.
- Additional BIC- and CV-selected per-expert capacity vectors are constructed before confirmation, using already fitted candidates. They are diagnostic only; no replacement or retuning of the submitted R4.
- 2025 confirmation uses original R4 monthly manifests (per-month earliest 5% exclusion), all rows by default; checks original FDS and nominal aggregate n, RMSE, MAE, bias.
- R6: same 25,971 window-specific match records, all three windows separately, verify nominal prediction equality.
- 2,000 UTC-day paired bootstrap replicates; independent buoy comparison is descriptive for this sample. Convergence failures recorded; all modes and test caps use separate contract-hashed prefixes.
- 2025 and buoy data never used to choose capacities. BIC/CV on the balanced sample are retrospective diagnostic evidence and not proof that these criteria were applied in the original study.

FULL includes 10 fresh full alternative expert fits, 5 original frozen expert BIC evaluations, 30 CV expert fits; GMM training is CPU-bound and can take hours. Checkpoints uploaded in batches (each expert's three choices, and each three evaluated months); 429 exponential or Retry-After cooldown. Results ZIP generated automatically.
