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

## 4. `run4.py`: discovery restricted to the training subset

Sections 2 and 3 discovered the motifs on the whole signal file, so validation and test sequences
contributed to the dictionary every PFM arm used. `run4.py` reruns autoseed separately for each
training size, on that subset's own reads, so nothing outside the training data is seen before the
test set is scored. Architecture, split, optimiser, seeds and early stopping are unchanged;
`count_threshold` becomes `'auto'`, since a threshold tuned for 50787 reads finds nothing in a
1000-read subset.

The dictionary itself now has to be learned, and its size scales with the data: **4 motifs at
n=2000, 17 at 8000, 39 at 32000** (at most 42 are kept, so only the full-file run was capped).

Mean test AUROC over two seeds, against the same arms discovered on the whole file:

| n train | motifs | arm | train-only | whole-file | inflation | gain over `cnn_free` |
|---|---|---|---|---|---|---|
| 2000 | 4 | `cnn_pfm` | 0.728 | 0.770 | +0.042 | +0.019 |
| 2000 | 4 | `cnn_pfmtrain` | 0.730 | 0.765 | +0.035 | +0.020 |
| 8000 | 17 | `cnn_pfm` | 0.794 | 0.800 | +0.006 | +0.033 |
| 8000 | 17 | `cnn_pfmtrain` | 0.797 | 0.802 | +0.005 | +0.036 |
| 32000 | 39 | `cnn_pfm` | 0.830 | 0.831 | +0.000 | +0.022 |
| 32000 | 39 | `cnn_pfmtrain` | 0.838 | 0.840 | +0.002 | +0.030 |

- **The motif advantage survives, and the controls hold.** With discovery confined to the training
  data the gain over the free network is +0.019 to +0.020 at n=2000, +0.033 to +0.036 at n=8000 and
  +0.022 to +0.030 at n=32000, while `cnn_randfrozen` stays at or below the free baseline
  everywhere (-0.008 to +0.004).
- **But the leakage inflated the small-n result badly, and only the small-n result.** At n=2000 the
  whole-file dictionary was worth an extra 0.035 to 0.042 AUROC - roughly twice the real effect -
  because 4 motifs found in 1000 reads are a far worse dictionary than 42 found in 50787. At 8000
  the inflation is 0.005 to 0.006 and at 32000 it is within noise.
- **So the four-fold sample-efficiency claim does not hold in this form.** With an honest pipeline
  the hybrid at n=2000 reaches 0.730 against the free network's 0.709, and the free network needs
  about 4000 to 5000 sequences to match that, not 8000. The advantage peaks in the middle of the
  range, where enough data exists to find a usable dictionary but not enough to learn the filters
  from scratch.
- **The leakage effect here is the mechanism this repo's leakage experiment describes,** arriving
  in our own benchmark: a component fitted on data that includes the evaluation set flatters every
  arm that uses it, most when that component is otherwise weakest.

## 5. `run4b.py` and `compute_flops4.py`: where the curves cross, and what it costs

Section 4 left the 0.75 set point unresolved: every arm jumped from below it at n=2000 to above it
at n=8000, so the grid could not say how much data the motif prior actually saves. `run4b.py` adds
n=4000 and n=6000 through the same leakage-free pipeline (`run4.discover`, same split, same arms,
same training loop) and writes `pfm_init_cnn_trainonly_intermediate.tsv`, leaving the run4 results
untouched. `compute_flops4.py` then redoes the section 3 accounting over all five sizes.

Mean test AUROC over two seeds, discovery on the training subset only:

| n train | motifs | `cnn_free` | `cnn_pfm` | `cnn_pfmtrain` | `cnn_randfrozen` |
|---|---|---|---|---|---|
| 2000 | 4 | 0.7092 | 0.7281 | 0.7296 | 0.7133 |
| 4000 | 8 | 0.7234 | **0.7681** | **0.7704** | 0.7252 |
| 6000 | 14 | 0.7488 | 0.7838 | 0.7828 | 0.7389 |
| 8000 | 17 | 0.7610 | 0.7941 | 0.7969 | 0.7534 |
| 32000 | 39 | 0.8076 | 0.8301 | 0.8377 | 0.8022 |

Training FLOPs to the first size whose mean test AUROC reaches each set point:

| set point | `cnn_free` | `cnn_pfm` | `cnn_pfmtrain` | `cnn_randfrozen` |
|---|---|---|---|---|
| 0.75 | 1.169e12 (n=8000) | 9.186e11 (n=4000) | **8.818e11** (n=4000) | 1.169e12 (n=8000) |
| 0.80 | 2.369e12 (n=32000) | **1.862e12** (n=32000) | 2.031e12 (n=32000) | 2.200e12 (n=32000) |

- **The sample saving at 0.75 is about two-fold, not four-fold.** The PFM arms cross the set point
  at n=4000 and the free network at n=8000; since the free network is still at 0.7488 with 6000
  sequences, the true ratio is between 1.5x and 2x. This confirms the 4000-to-5000 estimate made in
  section 4 from the endpoints alone.
- **The advantage peaks at n=4000, at +0.045 to +0.047 over the free network,** against +0.019 to
  +0.020 at n=2000 and +0.022 to +0.030 at n=32000. Eight motifs from 2000 training sequences are
  enough to help substantially, four are not, and by 32000 the free network is learning its own
  filters. `cnn_randfrozen` tracks the free baseline at every size (-0.010 to +0.004), so the
  benefit is in the motif content rather than in having frozen channels.
- **The two set points save compute for different reasons.** At 0.75 the PFM arms need 1.27x to
  1.33x fewer training FLOPs, entirely because they need half the sequences; they actually take
  *more* epochs there (12.0 to 12.5 against the free network's 10.5), which partly cancels the
  data saving. At 0.80 every arm needs n=32000, so the 1.17x to 1.27x saving is entirely fewer
  epochs to the best checkpoint (5.5 to 6.0 against 7.0).
- **Per-sequence cost is identical across every arm and size:** 3.564e6 FLOPs forward and 9.462e6
  forward plus backward, because conv1 is held at 128 output channels however many of them the
  dictionary supplies (8, 16, 28, 34 or 78). This was measured at each size rather than assumed, so
  the AUROC gain carries no inference premium.
- **Discovery is cheap but no longer outside the budget.** autoseed took 9, 14, 28, 35 and 78
  seconds at the five sizes. It is not a torch graph, so `FlopCounterMode` does not see it; the
  underlying k-mer arithmetic is of order 1e7 operations, negligible against 1e12 of training, but
  the wall-clock column is recorded in `pfm_init_cnn_trainonly_compute.tsv` rather than hidden.

The weakest step in this evidence is epochs-to-best: it is a discrete count selected by patience-8
early stopping on validation AUROC from two seeds, so the convergence component of the compute
saving is much less firmly established than the sample component.

## Scope

Two seeds, one dataset, and a shuffled rather than genomic background, so the discriminative task
is easier than a real enhancer-versus-genome comparison. The 81574 training point is omitted. In
`run4.py` both seeds share one training subset per size, so the seed varies model initialisation
but not which sequences are seen; subset-to-subset variance in the discovered dictionary is
therefore not measured. Sections 2 and 3 are retained as published but should be read with section
4's inflation column; `run4.py` and `run4b.py` are the pipeline to extend. The five sizes share
one training subset each, so the set-point crossing is located on a single draw of the data;
repeating the sweep over independent subsets is the first thing that should be done to it.
