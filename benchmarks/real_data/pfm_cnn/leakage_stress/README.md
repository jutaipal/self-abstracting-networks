# Leakage audit and deliberately contaminated designs (STARR-seq, PFM-CNN)

Run on 23 Dec 2026. Scripts import `run3.py`/`run4.py` from the parent directory.

## 1. `audit.py`: the data (output in `audit_output.txt`)
- 134 distinct exact duplicates, all within the signal file (135 redundant rows); no reverse-complement duplicates.
- Near-duplicates (>=20 shared canonical 16-mers of 65): 323 pairs, all signal-signal. Under the real split
  (perm seed 0) 51 of 10000 test reads (0.5%) have one in the training pool.
- `80bpshuffled.seq` is **row-paired** with the signal file: mononucleotide composition identical in 100% of rows
  (0.05% for a random re-pairing), dinucleotide composition not preserved. About 80% of test reads therefore have
  their partner, with the opposite label, in the training pool. Composition is uninformative by design.

## 2. `contam.py`: test reads placed in training (`contam_{0,1}.tsv`)
Training size fixed at 4000; a fraction f is taken from the test split with labels, the dictionary is discovered on
that contaminated set, early stopping uses the clean validation split. Clean = test[4000:] (6000 reads, never
leaked); leaked = test[:400] (in training for every f>0). Two seeds (different clean subsets). Arms: four CNN arms,
motif-score logistic regression (features-first), 6-mer and hashed 12-mer logistic regression.
The 400-read leaked set has a sampling SE of about 0.025, so gaps below ~0.03 are noise (f=0 gaps are +0.01 to +0.04).

### Results (mean of 2 seeds; `contam_{0,1}.tsv`)
Clean AUROC (6000 never-leaked reads) is unchanged by contamination for every arm, so leakage inflates the leaked-read score
without changing what is learnable. Leaked-set AUROC and the gap (leaked - clean) by fraction f of the 4000 training reads taken from test:

| arm | clean f=0 | clean f=1.0 | leaked f=0 | leaked f=1.0 | gap f=1.0 |
|---|---|---|---|---|---|
| `cnn_free` | 0.717 | 0.716 | 0.744 | 0.932 | +0.22 |
| `cnn_pfm` | 0.764 | 0.758 | 0.800 | 0.967 | +0.21 |
| `cnn_pfmtrain` | 0.762 | 0.759 | 0.800 | 0.961 | +0.20 |
| `cnn_randfrozen` | 0.717 | 0.719 | 0.744 | 0.936 | +0.22 |
| `motif_logreg` (features only) | 0.678 | 0.661 | 0.688 | 0.699 | +0.04 |
| `kmer6_logreg` | 0.653 | 0.661 | 0.629 | 0.958 | +0.30 |
| `kmer12_logreg` (hashed, high capacity) | 0.651 | 0.638 | 0.627 | 1.000 | +0.36 |

- **Ranking flips under leakage.** Clean: `cnn_pfm` > `cnn_free` > `motif_logreg` > k-mer models. On leaked reads: 12-mer memoriser
  (1.000) > CNNs (0.93-0.99) > `motif_logreg` (0.70).
- **Only the model that cannot memorise ignores leaked reads** (gap +0.01 to +0.04), but it is also the weakest clean predictor.
- **The CNNs overfit without any leakage** (train AUROC 0.94-1.00 against clean test 0.72-0.76 at f=0); leakage exposes the memorisation.
- **The motif prior does not protect against leakage:** the `cnn_pfm` gap equals the `cnn_free` and random-frozen gaps.
  Dictionaries discovered on the contaminated set had 6-10 motifs, not clearly different from the clean 7-10.
- Caveats: the leaked set is 400 reads (SE about 0.025, so gaps below ~0.03 are noise), two seeds, flawed splits only (no homology clustering).
