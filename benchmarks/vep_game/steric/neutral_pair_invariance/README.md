# Neutral-pair invariance penalty vs the current recipe (feature-kept task)

Benchmarks one change against the current training recipe: an extra loss term
`lam * mean((f(ref) - f(alt))^2)` over label-preserving 1-bp pairs on the **train** split.
Everything else is identical — same bundle, same models, same seeds (201–203), same epochs, same
optimiser; the baseline arm (`lam = 0`) runs the unmodified loop copied from
`steric/run_track1.py:train_one`.

The pairs are generated here with the project's own rule, `_scan_sites(alt) == _scan_sites(ref)`,
because `build_feature_kept.py` emits neutral variants for the test split only
(`add_variants(..., add_neutral=False)` on train). 3,584 verified pairs from 1,792 train sequences.

## Result (3 seeds, mean ± sd; lower clutter is better)

See [SUMMARY.txt](SUMMARY.txt) and [all_results.tsv](all_results.tsv).

`motif_3d_learned_maxwarm` (M=48, W=7, 40 epochs), change vs `lam = 0`:

| lam | seq_r | snv_r | neut_rms | null/causal energy |
|---|---|---|---|---|
| 0 | 0.541 | 0.674 | 0.224 | 0.0367 |
| 1 | +1.5 % | +1.3 % | −1.7 % | −6.7 % |
| 3 | +4.4 % | +1.8 % | **−17.9 %** | **−38.0 %** |
| 10 | +5.1 % | +0.5 % | **−48.8 %** | **−76.3 %** |
| 30 | +2.9 % | −2.3 % | **−72.0 %** | **−93.3 %** |

Every seed moves the same way at `lam >= 3` (paired differences in SUMMARY.txt), and accuracy does
not pay for it until `lam = 30`, where `snv_r` finally drops 2 %. `lam = 10` is the knee.

`short_kmer_cnn` (channels 48, kernel 5, 30 epochs) went the other way: clutter rose 50–120 % while
accuracy improved 1–3 %. Its baseline clutter on this bundle (0.084 ± 0.072) is both far below the
motif bank's and dominated by seed variance, and the ordering is reversed from published FK-DREAM
(where the CNN is the cluttered one, 0.343 vs 0.255), so **the CNN arm here is not interpretable**
and needs the real bundle.

## The real feature_kept_dream bundle

`demo_train.txt` ships in `de-Boer-Lab/random-promoter-dream-challenge-2022` under `data/`, and its
SHA-256 matches the digest the builder pins
(`277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede`), so the published task was
rebuilt exactly (3,129 train / 1,011 val / 1,057 test, 6,258 verified neutral train pairs).
Results in [SUMMARY_dream.txt](SUMMARY_dream.txt) and [dream_results.tsv](dream_results.tsv):

| model | lam | seq_r | snv_r | neut_rms | null/causal |
|---|---|---|---|---|---|
| `motif_3d_learned_maxwarm` | 0 | 0.605 | 0.800 | 0.271 | 0.0438 |
| | 3 | +7.8 % | +2.3 % | **-28.9 %** | **-50.6 %** |
| | 10 | +9.6 % | +1.9 % | **-52.0 %** | **-77.9 %** |
| `short_kmer_cnn` | 0 | 0.488 | 0.721 | 0.197 | 0.0220 |
| | 3 | -0.6 % | +1.0 % | +11.7 % | +4.0 % |
| | 10 | +8.2 % | +4.2 % | **-15.8 %** | **-39.1 %** |

The motif bank improves on every axis at both weights. The CNN needs the larger weight before the
penalty bites (at `lam = 3` its clutter rises), and even at `lam = 10` the reduction is a third of
the motif bank's — consistent with its clutter coming from 12.7k free parameters rather than from
one soft matching layer. The synthetic-background run below reaches the same conclusion for the
motif bank, and its CNN arm proved uninterpretable, which is why the real bundle matters.

## Earlier synthetic-background run

## Files

- `make_fk_bundle.py` — builds the bundle; captures the 48-word catalogue the builder keeps internal
- `run_compare.py` — pair generation, the training loop with the penalty, evaluation via `evaluate_native`
- `summarise.py` — aggregation, including paired per-seed differences
- `dream_results.tsv`, `SUMMARY_dream.txt` — the real feature_kept_dream results
- `all_results.tsv`, `SUMMARY.txt` — the synthetic-background results

## Reproduce

```bash
python make_fk_bundle.py --source /path/to/random-promoter-dream-challenge-2022/data/demo_train.txt
python run_compare.py --models motif_3d_learned_maxwarm short_kmer_cnn \
    --seeds 201 202 203 --lams 0.0 1.0 3.0 10.0 30.0
python summarise.py all_results.tsv
```
