# Verbatim User Prompts — Connectome Extension: Slope Shoulder Detection & Recursive Discovery (2026-12-27)

- **Date:** 2026-12-27 (UTC)
- **Conversation ID:** `5543c501-f96e-40fe-8ebb-74a6169f4217`
- **Branch:** `connectome-extension`
- **Starting commit:** `1ebd0daceb5e651e4fb63b0510cc678db96e0112`
- **Resulting commit:** `57b8fa2c514a62d6183444319b0f46459e85d7fc`

## Verbatim prompts

1. `2026-12-27T11:27:18Z`
> Continue the graph motif discovery research in https://github.com/jutaipal/self-abstracting-networks on the `connectome-extension` branch, starting from commit `1ebd0daceb5e651e4fb63b0510cc678db96e0112`.
>
> **Mission:** Generalise the AutoSeed/SeedExtender paradigm from one-dimensional sequences to arbitrary branching and recurrent graphs. Discover genuine rare structures alongside abundant structures, and compare biological connectomes with trained artificial neural networks.
>
> **Immediate tasks:**
> - Review `connectome/run/slope_search.py`, `owner_search.py`, `overnight_counts.py` and the previous research reports.
> - Validate and correct the experimental slope-based shoulder detector before undertaking expensive computation.
> - Detect shoulders by predicting local slopes along parallel graph-edit directions, without subtracting entire previously discovered features. Use absolute background-corrected excess counts, not enrichment ratios, to determine local maxima.
> - Test sensitivity using planted rare motifs, dominant-feature variants, heterogeneous correlated backgrounds and randomised graphs. Compare against conventional local maxima and directional shoulders.
> - Investigate whether the current 128-candidate limit suppresses rare features. Remove or replace it if feasible.
> - Run recursive discovery on the Drosophila connectome, targeting subgraphs of up to 16 neurons initially. Extend further if scientifically justified. Subsequently compare with C. elegans and matched trained ANNs.
>
> **Implementation and validation:**
> - Retain the exact C ownership-counting engine and reuse compatible cached randomisations.
> - Avoid constructing the entire motif-space graph unnecessarily. Preserve the local-search philosophy of AutoSeed.
> - Calibrate slope statistics using empirical nulls and appropriate multiple-testing corrections. Distinguish exploratory adaptive discoveries from independently validated results.
> - Use available CPU/GPU resources appropriately. Establish correctness before optimisation.
> - Preserve checkpoints, raw counts, seeds, statistical results, negative results and reproducible commands. Run extended external computations with nohup.
>
> Commit code, tests, intermediate results and research conclusions to `connectome-extension`, leaving main unchanged. Record the prompts on the prompts branch.
>
> Exercise independent scientific judgement. The proposed slope method is a hypothesis, not a requirement to defend. If another approach better achieves the mission, investigate it and document why.
