# Discovered motifs inside a CNN: a controlled test on STARR-seq promoters

Does supplying discovered PWMs to an end-to-end network help, and if so where? Data are the autoseed
repository's `STARRseq_promoter_80bp.seq` (50787 promoter reads) against `80bpshuffled.seq`
(50787 shuffled reads), 80 bp, binary classification.

Motifs come from **motifscan** (`pip install git+https://github.com/jutaipal/motifscan.git@23e4fc8`,
imported as `tss_motif`, the commit the mechanism-resolved workflows pin). It supplies in Python
what `autoseed_v2.2.py` needs four compiled C binaries for, so the discovery step is reproducible
from a clean checkout: `python make_motifs.py SIGNAL.seq BACKGROUND.seq .` writes
`pfm_autoseed/` (42 de novo motifs, widths 6-18, 1.3-14.9 bits, including recognisable ETS
`CCGGAAGT`, bZIP/CREB `TACGTCAT`, BANP `TCTCGCGA` and CEBP `TGCGCA` sites) and `pfm_motifscan/`
(the 8 refined seeds named in the pfm-based classifier notebook, via `build_motifs`).

Both experiments use one seeded three-way split - test 10000, validation 10000, training from the
remaining 81574 - identical for every arm and every training size, AUROC as the metric, early
stopping on validation AUROC, and batch 256. Set `AUTOSEED_DATA` to the directory holding the two
`.seq` files. Two seeds throughout.

## 1. `run2.py`: the notebook's architecture, reworked

`MotifConvClassifier` (fixed PFMs with a learnable per-motif stringency `alpha`, optional free
filters, bi-strand convolution, max/sum pooling, linear head) against the plain `SeqCNN`. The
learning rate is chosen per arm from {1e-3, 1e-2} by validation AUROC at n=8000; at 1e-3 the PFM
arms score 0.60-0.69 and at 1e-2 0.67-0.71, which is why the original notebook needed 158 epochs at
batch 2048. Mean test AUROC over two seeds:

| n train | pfm_fixed8 | pfm_fixed42 | pfm_free | pfm_both42 | seqcnn |
|---|---|---|---|---|---|
| 2000 | 0.652 | 0.681 | 0.603 | 0.692 | **0.710** |
| 8000 | 0.690 | 0.723 | 0.667 | 0.712 | **0.763** |
| 32000 | 0.693 | 0.735 | 0.714 | 0.747 | **0.811** |

The fixed arm behaves as the theory predicts but loses: with 127 trainable parameters its train
AUROC exceeds its test AUROC by 0.005 at n=32000, against 0.103 for the CNN and 0.238 for free
filters at n=2000. It is underfitting, not over-regularised. Going from 8 to 42 motifs gains
0.03-0.04, and adding 11 free filters with the overlap penalty gains a further 0.01.

**This comparison is confounded.** `MotifConvClassifier` is one convolution feeding a linear head
while `SeqCNN` has two convolutions and an MLP head, so it mixes fixed-versus-free filters with
shallow-versus-deep readout, and the hybrid arm had 11 free filters against the CNN's 128.

## 2. `run3.py`: the fair comparison

Every arm is the same network - `conv1(4 -> 128, w15) / pool4 / conv2(128 -> 64, w7) / pool4 /
fc(320 -> 64) / fc(64 -> 1)` - with the same optimiser, split, seeds and early stopping. Only the
contents of the 128 first-layer channels differ. Motif channels are
`tss_motif.pwm_filters(motifs, width=15, strands=2, scale=0.1)`: centre-padded log-odds with
reverse complements, 84 channels, leaving 44 trainable.

| arm | first layer |
|---|---|
| `cnn_free` | 128 trainable, randomly initialised |
| `cnn_pfm` | 84 frozen motif channels + 44 trainable |
| `cnn_pfmtrain` | 84 motif-initialised but trainable + 44 trainable |
| `cnn_randfrozen` | 84 frozen random channels, scale-matched to the motif filters, + 44 trainable |

Mean test AUROC over two seeds (`pfm_init_cnn_fair_comparison.tsv`):

| n train | cnn_free | cnn_randfrozen | cnn_pfm | cnn_pfmtrain |
|---|---|---|---|---|
| 2000 | 0.709 | 0.704 | **0.770** | 0.765 |
| 8000 | 0.761 | 0.743 | **0.800** | 0.802 |
| 32000 | 0.808 | 0.799 | 0.831 | **0.840** |

- The motifs help at every size and most when data is scarce: +0.061, +0.039, +0.023 to +0.032.
  Across seeds the gain is reproducible to within 0.006.
- `cnn_randfrozen` sits at or below the free baseline (-0.005 to -0.018), so the gain comes from
  what the motifs encode, not from holding part of the layer fixed. This is the control the first
  comparison lacked.
- The hybrid matches the free network's 8000-sequence score using 2000 sequences, a four-fold
  sample-efficiency gain on real data.
- Frozen wins at 2000 and trainable wins at 32000, which is what one expects if a prior is worth
  keeping while evidence is thin and worth relaxing once it is not.

## 3. Compute (`compute_flops.py`, `pfm_init_cnn_compute.tsv`, `pfm_init_cnn_setpoints.json`)

Per-sequence cost is measured with torch `FlopCounterMode` (multiplies and adds counted alike;
elementwise ops, pooling and the optimiser update are not counted, so these are floors). All four
arms share one architecture, so per-sequence cost is identical - 3.564e6 forward, 9.462e6
forward and backward - and the whole difference between them is how much data and how many epochs
each needs. Training FLOPs for a run are `epochs_to_best * (n_train * fwd_bwd + 10000 * fwd)`.

Cheapest configuration reaching each set point, on mean test AUROC:

| set point | arm | n train | mean AUROC | train FLOPs |
|---|---|---|---|---|
| 0.75 | `cnn_pfmtrain` | 2000 | 0.765 | **7.37e11** |
| 0.75 | `cnn_pfm` | 2000 | 0.770 | 8.73e11 |
| 0.75 | `cnn_free` | 8000 | 0.761 | 1.17e12 |
| 0.75 | `cnn_randfrozen` | 32000 | 0.799 | 2.20e12 |
| 0.80 | `cnn_pfmtrain` | 8000 | 0.802 | **8.91e11** |
| 0.80 | `cnn_free` | 32000 | 0.808 | 2.37e12 |
| 0.80 | `cnn_randfrozen` | - | not reached | - |

About 1.3 to 1.6 times less training compute to reach 0.75, and 2.7 times less to reach 0.80. The
compute saving is smaller than the four-fold data saving because the motif arms sometimes need more
epochs at a given size, and unlike MR001 there is no inference saving at all: the hybrid costs
exactly what the CNN costs per sequence. The gain here is in data and training, not in the
arithmetic of a forward pass. `cnn_pfm` at n=8000 reaches a mean of 0.79995, so it misses the 0.80
set point by 5e-5 and is credited at 32000; `cnn_pfmtrain` carries that set point instead.

## Scope

Two seeds, one dataset, and a shuffled rather than genomic background, so the discriminative task
is easier than a real enhancer-versus-genome comparison and leakage is not tested here. The 81574
training point is omitted; the motif advantage shrinks with n (0.061 to 0.039 to about 0.028), so
the trend matters more than that endpoint. The motifs were discovered on the full signal file,
including sequences that later appear in validation and test, which inflates all PFM-using arms
equally but should be redone with discovery restricted to each training subset.
