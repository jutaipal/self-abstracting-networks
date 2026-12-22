# Sahu GAME classification prototype

Two evaluator names share the GAME point prediction interface. Raw uses original signal vs shuffled control, not measured inactive promoters. Feature-kept uses an explicit OR of selected PWM occurrences as binary ground truth, not original experimental labels. No quantitative effect sizes are invented.

Source: Sahu et al. 2022, DOI 10.1038/s41588-021-01009-4; see ../../../../workstreams/self_abstracting/experiments/sahu_sequence_map/DATA_SOURCE.md on sahu-residual-power for pinned autoseed inputs. Use held-out input files and a motifscan-derived bank discovered on separate training data. Verify cell type and assay metadata before running. No training-data independence is established by this prototype.

```sh
nohup python prepare.py signal_test.seq background_test.seq data > prepare.log 2>&1 &
# Feature-kept: use a separate output directory and add --motifs bank.json --active 0,1
nohup apptainer build evaluator.sif evaluator.def > build.log 2>&1 &
# After completion:
nohup apptainer run --bind "$PWD/data:/data" evaluator.sif HOST PORT /output --data /data/raw.tsv --cell-type VERIFIED_CELL_TYPE --name sahu_raw > evaluation.log 2>&1 &
```

Use --name sahu_feature_kept and the generated feature-kept TSV for the second task. Bind a writable output directory. JSON transport only; predictor must return a scalar point score with larger values indicating greater activity. Reports AUROC/AUPRC and prevalence, preserves raw scores and actual task metadata. No threshold is fitted on test labels.

Status: initial implementation, not executed. The motifscan threshold convention must be verified against the installed version; the independent scanner intentionally fails closed if sites differ. Actual motif discovery/export, Markov background, rare-motif strata, independent split audit, permutation tests, GAME mock and live integration tests remain pending. Do not publish as a validated GAME module yet.
