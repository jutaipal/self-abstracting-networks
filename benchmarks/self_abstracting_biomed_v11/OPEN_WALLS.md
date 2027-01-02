# Open Walls & Resolved Walls Audit (`v10 → v11`)

## Resolved in `v11`

- **`v10` Wall 2 (Cold-Start Unseen-Protein DTI Capped at `0.549` on BioSNAP `GF-Miner`) — SHATTERED:**
  Replacing BioSNAP's single-row-per-GO deduplicated file with the unmodified EBI Human Gene Ontology (`goa_human.gaf.gz`, `99.4%` UniProt overlap, `5,977` shared GO terms) jumped cold-start unseen-protein drug-target discovery to **`0.9118` AUROC** with a 5-term pure symbolic Crystal law (`0.0%` Null FD) and lifted 4-scale cold-start clinical polypharmacy to **`0.7511` AUROC**.

## Remaining Open Boundaries (Honest Scientific Limits)

1. **Wall 1 — Ultra-Rare (`0.20%`) Virtual Screening Pure Symbolic Discovery (`MUV-548` / `MUV-644`):**
   With only ~6 positives in `val_confirm`, positive-contrast balanced-BCE discovery still conservatively selects `0.0` Crystal terms at `0.0%` Null FD, while entropy-scaled `V11_Hybrid` reaches `0.630–0.668` and 2048-bit Morgan ECFP4 leads at `0.867–0.946`. Requires discrete 2–3 hop hashed subgraph tokens inside the MDL vocabulary.
2. **Wall 2 (New in `v11`) — Selective Negative Transfer in Unconditional Warm-Start Dialect Transfer:**
   Transferring 44.8k in-vitro CYP+Ames macros lifted `TDC_pgp` (`+0.019`) and `TDC_herg` (`+0.007`), but hurt small-N `TDC_dili` (`N=475`, `-0.060`). Requires an explicit confirm-set 1-bit MDL gate competing Cold-Start vs. Warm-Start.
3. **Wall 3 — Small-N Human Pharmacokinetics (`TDC_half_life_obach`, `TDC_bioavailability_ma`):**
   Global/2-hop continuous graph operators trail 2048-bit Morgan ECFP4 (`-0.004` vs `0.156` $R^2$ on Half-Life; `0.533` vs `0.734` AUROC on Bioavailability), confirming that specific metabolic soft-spot substructures dominate small-N in-vivo PK.
