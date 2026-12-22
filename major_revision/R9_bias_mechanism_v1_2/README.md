# ASR R9 v1.2 — full verification and exact split repair

The v1.1 February 2025 assertion arose because its split count was `int(0.05*N)`, whereas the immutable R4 confirmation manifest records the nearest integer `round(0.05*N)`. Six 2025 months differ by one row. v1.2 uses the archived split count, verifies it against round and checks the remaining row count, frozen policy, file SHA-256 hashes, chronological row alignment and the archived prediction values. No model or controller parameter was changed.

For the harmonized comparison, 2024 uses the same rounded count. Only May, August and October 2024 have a changed held-out count; the other nine monthly receipts may be reused from v1.0 or v1.1 after source, counts and contract audits. This is a three-row change to the harmonized protocol; the original 2024 sample is unchanged.

## Execution
Open `ASR_CYGNSS_R9_Bias_Mechanism_V1_2_Full_Verified_Colab.ipynb`, keep MODE=FULL, SYNC_HF=True and the HF_TOKEN secret. Run all. Alternatively, use the full verified result and checkpoint ZIP provided in chat, set USE_VERIFIED_BUNDLE=True and upload it when prompted. The notebook verifies its SHA-256 and the exact contract, imports all 24 receipts, regenerates diagnostics and uploads them. No full archive download is needed in bundle mode.

## Full-data validation (not a smoke test)
- 24 months completed; 2024 original N=11,849,756, 2025 original N=10,153,673.
- All 12 original annual reproduction checks passed.
- 2025 maximum individual archived prediction reconstruction discrepancy ≈1.04e-6 m/s.
- Full result tables, bootstrap and figures generated.
- Actual annual metrics are in annual_summary.csv and reproduction_check.csv.
- HF output is contract-specific: `diagnostics/R9_bias_mechanism_v1.2/full_f05fde19e34b`. The verified run was local (no HF write token); the Colab notebook uploads the results using the user's authorized token.
