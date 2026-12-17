# R009 initial synthetic smoke test — completed

Actual motifscan at 23e4fc8, source/protocol commit 3f742c5, generated outputs 9a9fd70, workflow 50042766908. No Sahu biological sequences used. 9000 synthetic sequences per class, 5400/1800/1800 per class for discovery/confirmation/evaluation; seed 9100, 170bp. Five planted motifs in overlapping signal sequences. [Exact inputs, matrices, scores, coordinates and metrics](smoke).

| Method | Activity neighbor AP | Mean planted-feature AP | Rarest planted-feature AP |
|---|---:|---:|---:|
| Canonical 5mer SVD30 UMAP | .688342 | .209136 | .019540 |
| Motif score UMAP | .764929 | .405250 | .646331 |
| Balanced motif UMAP | .769765 | .413995 | .654459 |
| Full balanced motif space | .769459 | .415835 | .677579 |

Five proposed matrices, three confirmed: CCGGAAGT (732 vs 14 confirmation carriers), GCCACCTG (112 vs 17), GGGnnnnnnnnnAAGT (140 vs 13). AP1-like TGAGTCA and Ebox CACGTG both had zero hits in both classes because strict > at the 99th-percentile score excluded ties at the maximum. This is a threshold implementation flaw; the enrichment Fisher test itself need not require the empirical background hit rate <=1%. Use inclusive >= at the fixed discovery threshold and report actual carrier counts. The gapped candidate might be redundant with ETS or other planted motifs; three confirmed matrices are NOT three uniquely recovered true mechanisms. No exact feature family recovery claim. The plotted geometry uses held-out activity label only for color and evaluation, but discovery uses labels on A. One synthetic seed, simple motif insertion positions; no calibration or Sahu claim. Preserve original smoke outputs unchanged. Subsequent inclusive cutoff run is a sensitivity analysis on same seed, not replication.
