# R014–15 | Continuous motif spacing adds a small predictive gain

19 December 2026 · Sahu GP5d promoter reads and matched shuffles · [Data and credits](DATA_SOURCE.md) · [Frozen protocol](SOFT_PROTOCOL.md)

The 12 spacing features selected on discovery reduced held-out pair log loss by **0.00250** over a model already using motif strength, sequence composition and unspaced co-occurrence (paired 95% CI 0.00053 to 0.00447). Correct rankings increased from 8,456 to 8,477 of 11,455. Most of the improvement over single motifs came from co-occurrence itself.

![Difference in matched pair log loss from unspaced model](sahu_r014/spacing.svg)

## R014 | Does continuous scoring recover evidence missed by a hard threshold?

[R012](SAHU_GRAMMAR_RESULTS.md) had at most ten discordant confirmation pairs per binary candidate. The new protocol e164bba retains the matrices and spacing catalogue. It changes the representation, nuisance terms, support statistic and holdouts. The within-split controls below isolate some of these differences.

Discovery on the original 15,000 pairs yielded 1,014 of 1,056 candidates with effective support ≥50, median 347 across all candidates. This measures how concentrated the squared score contributions are. It differs from a count of binary discordances. The [shortlist](sahu_r014/locked.json) was frozen in 7c341fd before testing 11,000 new pairs. All 12 had effective support above 50 in confirmation.

| Motif seeds | Gap (bp) | Confirmation z | Holm p | Shared-sign maxT p |
|---|---:|---:|---:|---:|
| GGGCATGT × GGGCATGT | 2 | 7.00 | 1.57e−11 | 0.00020 |
| GACATGT × GACATGT | 3 | 6.20 | 3.03e−9 | 0.00020 |
| GGGCATGT × GACATGT | 2 | 4.77 | 9.04e−6 | 0.00020 |
| TACGTCAT × TTTACGAC | 5 | 3.15 | 0.00735 | 0.0110 |
| TACGTCAT × TACGTCAT | 5 | 2.53 | 0.0457 | 0.0602 |

Both leading self pairs place starts 10 bp apart. They share sequence preferences and could describe the same pattern. The fifth detection is borderline. Each feature was tested conditional on the unspaced model, without conditioning on the other shortlisted windows. Directional Holm is the planned decision rule. The shared-sign maximum check has a Monte Carlo floor of 1/5,001. Both procedures are approximate.

| Representation | Pair log loss ↓ | Correct (%) | Loss reduction vs unspaced |
|---|---:|---:|---:|
| Motif scores, soft totals, di/tri counts | 0.52018 | 73.08 | −0.00903 |
| Plus 66 unspaced pairs | 0.51115 | 73.82 | — |
| Plus 12 shortlisted windows (primary) | 0.50865 | 74.00 | 0.00250 |
| Plus 12 single gaps | 0.50886 | 73.99 | 0.00229 |
| Plus 12 broad windows | 0.50888 | 73.79 | 0.00227 |
| Plus five confirmed windows | 0.50847 | 73.96 | 0.00268 |

Each spacing row adds to the unspaced model independently. All weights were fitted on discovery. The five-window result is secondary. [Attribution](sahu_r014/attribution.tsv) removes a single term with all other weights fixed. The mixed GGGCATGT × GACATGT term had slightly negative deletion cost despite its strong individual score, consistent with redundancy.

## R015 | What happens to the gain under simplification?

The [controls](sahu_r014/controls.tsv) were specified after confirmation in 53f1f7e before evaluation. They reuse the same evaluation pairs. The discovery procedure favoured soft features. These are descriptive comparisons, with nominal intervals.

- Replacing the five soft windows by binary hits reduced the gain to 0.00005. Each window had only [0–8 binary discordances](sahu_r014/hard_support.tsv) in evaluation. The normal interval for that sparse gain is unreliable.
- Moving all five gaps down or up by one base cost 0.00280 or 0.00206 versus the five original windows. This local sensitivity is compatible with better performance of some exact offsets. The independent broad-window shortlist still performed similarly to the exact shortlist.
- Replacing the first three and last two rows of the confirmation table by two within-group means retained 81.6% of the gain. The loss relative to five separate columns was 0.00049 (paired 95% CI 0.00010 to 0.00088). The first group alone contributed most of the gain. The next question is whether family means plus a small number of supported within-family contrasts recover the remainder on a fresh dataset.

This is prediction of promoter membership relative to a mononucleotide-matched shuffle. Local composition beyond the adjustment, a longer motif or repeated sequence could explain enrichment. No binding, physical interaction or quantitative expression effect follows from this result. The new holdouts exclude R011–13 and the 6,085-pair pilot, but related reads and use of this dataset elsewhere remain possible. Intervals condition on fitted models and assume independent evaluation pairs.

## Reproduction

Use the two pinned [autoseed files](DATA_SOURCE.md) in one directory. From this directory on the research branch run the following with a fresh output directory and cache. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, optional Matplotlib 3.10.8. The source verifies both SHA-256 digests and the Git blob ID of the reconstructed R011 split manifest.

```bash
python -m unittest test_soft_spacing
INPUT=/path/to/autoseed
for stage in discover confirm evaluate; do
    python soft_spacing.py "$stage" "$INPUT" --out rerun_out --cache rerun || exit 1
done
python spacing_controls.py "$INPUT" --out rerun_out --cache rerun
diff -qr -x spacing.svg sahu_r014 rerun_out
python plot_soft_spacing.py
```

All three tests passed. A clean rerun reproduced the six TSVs and locked JSON byte for byte here. Plotting reads the committed tables. [Discovery](sahu_r014/discovery.tsv) · [Confirmation](sahu_r014/confirmation.tsv) · [Prediction](sahu_r014/prediction.tsv) · [Code](soft_spacing.py) · [Controls code](spacing_controls.py)
