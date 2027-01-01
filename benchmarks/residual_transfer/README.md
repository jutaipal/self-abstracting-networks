# Approximate neural transfer with hierarchical residual coding

[Residual_transfer.pdf](Residual_transfer.pdf) · [Frozen protocol](PROTOCOL.md) · [Machine-readable summary](results/summary.json) · [Codec](../../san/hasa/residual_transfer.py) · [Tests](../../tests/test_residual_transfer.py) · [Previous alignment study](../aligned_transfer/README.md)

**The transferred computation beat matched shuffles. Local coding was still smaller.** The first eight networks saved 39.39 bytes versus shuffled donor weights and 34.15 versus shuffled probe pairing. Both comparisons include the order, template and all corrections. Repeating with eight new recipient fits saved 35.29 and 30.06 bytes. The local alternative saved 1,690.25 and 1,694.375 bytes versus transfer. Decoded weights were identical across all three comparisons at each precision. All 16 recipients passed the ordinary predictive gate. Thirteen passed after the one-pixel shift.

> OK, can you now transfer approximate computations and encode the residuals hierarchically, and test whether this beats shuffled controls after accounting for the MDL of alignment and residuals, without losing predictive power?

2027-01-01 · Codex, GPT-6 · math-graph-rank-splits. Prior checkpoint `35d07700aadc491ecd7ef313908cc217b1a78d56`. Frozen protocol `6dab9699b38ebe3cd9ebd003fc536d993c4770eb`. API and tests `69b61de3ee54550af617a3d3fdbc60a21a1eafd9`. Frozen fits `80733615ce44bfc9ead2b8c43fd7febd4d2f29d9`. Evaluation `f08d92282e8399f1c064ade3b84a0c4782bcab65`. Program bundles through `8faef2702b1bd2be14a894f8b95302583a929da4`. Exploratory rematching tests `296735f56b61408316fb3a0ac85021b99f019d2f`. SHA-256 of `results/summary.json` is `16504b10b27f9535cf957fac8a7763e3b558e4980a3dae649a5d915481cc51c5`.

## What was transferred

The [earlier experiment](../aligned_transfer/README.md) could only earn savings from a few extra complete merges. This test gives partial matches a direct effect on code length. Each aligned affine layer receives a shared signed linear map and each recipient scales it. The hierarchical correction then restores the coefficients of the requested model. The output of a layer before its nonlinearity can be written as

$$hW+b = 2^{-p}\left(g(hT)+hR\right)+b,$$

where $T$ is a signed donor computation, $g$ its fitted integer gain and $R$ the remaining integer matrix. The formula is for the aligned, rounded target. The decoder materializes the sum and undoes the permutation before running the original dense inference path. No speedup is assumed.

1. Use the four earlier donors and the earlier recipient order maps. Verify that recomputing them from 384 unlabelled training images gives the archived maps. For the repeat fit all networks from scratch and recompute the orders with the same rule. Maximize one-to-one similarity separately by layer with 90% post-ReLU and 10% preactivation correlation. The first donor sets the reference.
2. Fit the donor-only vocabulary and run four retained rounds on every donor. Pair computations become children of four-, eight- and finally sixteen-input computations. Average the expanded donor coefficients in each position and take their signs (zero maps to +1). The result is a signed sum per output. The donor trees are distilled to these signs. Their original slopes and individual identities are unnecessary at decode time.
3. For precision p set $Q=\operatorname{round}(2^pW_{source})$ in aligned order. The integer minimizing $\lVert Q-gT\rVert_F^2$ is the nearest integer to $\langle Q,T\rangle/\lVert T\rVert_F^2$, since the objective is a quadratic in g. Fit one gain per layer and set $R=Q-gT$. The gain minimizes squared error, so shorter code length is an empirical test. Biased or uninformative directions need not help. The local arm uses the same coding options with $R=Q$ and no order map or predictor.
4. Code each layer either directly or after four recursive integer lifting steps over adjacent inputs. On a pair $(u,v)$, store $d=v-u$ and $a=u+\lfloor d/2\rfloor$. Recurse on a alone. Invert by $u=a-\lfloor d/2\rfloor$, $v=u+d$. The five bands are a block of averages and four increasingly fine sets of differences. At every depth the previously reconstructed average is retained. Use whichever layout has fewer serialized bytes, preferring direct on ties.
5. In each band send a sign plane and a Rice code for the magnitude m. First send a unary quotient then refine with k binary remainder planes in decreasing significance. Before padding, n values need $n(k+2)+\sum_i\lfloor m_i/2^k\rfloor$ bits plus the eight-bit k. Exhaustively minimize this expression over k from zero through the largest magnitude's bit length. The all-zero case is included. A fully decoded coefficient is exact on the selected lattice. Partial views are diagnostic decodes of a full stream.
6. The optional lossless mode appends the XOR of original and rounded float32 bits in the original order, grouped into bit planes and zlib-compressed, with a four-byte length. This tail is identical across control arms because the rounded model and original model are held fixed. It preserves signed zeros and all other stored float32 bits. Round trips were checked against the source arrays and prediction bytes.

The experiment uses the earlier neutral math price. It isolates residual coding and supplies no new result on price cycling. For background see Ainsworth, Hayase & Srinivasa, [Git Re-Basin](https://arxiv.org/abs/2209.04836) §3.1, Calderbank et al., [Wavelet transforms that map integers to integers](https://www.sciencedirect.com/science/article/pii/S1063520397902384), and the [Rice coding description in RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html). The code here separates signs and remainder planes.

## Standalone MDL and the practical decision

All lengths refer to raw standalone bytes with a common decoder. No ZIP metadata, timing log, donor checkpoint, random seed or calibration image is needed for replay. A complete payload has an RTP1 header with divisor, layer count, precision, order length, flags and dimensions. The map is a padded mixed-radix rank of the two hidden permutations. It costs 795 bits padded to 100 bytes. Each layer stores its exact biases, one bit per template sign and four bytes for the gain when applicable, a layout byte, and self-delimiting bands. A unique predictor per position makes the reference implicit. Nothing is looked up in a free model bank.

| Primary standalone component | Original fits | New fits |
|---|---:|---:|
| Header and exact biases | 700 | 700 |
| Recipient order | 100 | 100 |
| Template signs | 1,616 | 1,616 |
| Three fitted gains | 12 | 12 |
| Residuals including all mode and Rice bytes | 17,239.375 | 17,222.750 |
| **Total** | **19,667.375** | **19,650.750** |
| Local residuals alone | 17,277.125 | 17,256.375 |
| **Local including header and biases** | **17,977.125** | **17,956.375** |

A shared template used by M models breaks even when the per-model residual saving exceeds $100+12+1616/M$ bytes under fixed architecture and ordering. Observed savings were 37.75 and 33.625 bytes. Even an infinite batch cannot pay the 112 fixed bytes. At M = 8, ideal sharing of just the template gives 18,253.375 and 18,236.750 bytes per model. These two lengths are accounting sensitivities. The primary results use actual self-contained codes. If a different system supplies the template and order to the receiver at zero marginal cost, only the 12 gain bytes remain, but that is a different coding problem.

| Representation, mean bytes | Original fits | New fits |
|---|---:|---:|
| Previous four-round transfer with map | 21,689 | — |
| Transfer with progressive magnitude planes only | 19,710.125 | 19,691.625 |
| Transfer with four lifting stages everywhere | 19,675.750 | 19,658.500 |
| Transfer with shorter layout per layer | 19,667.375 | 19,650.750 |
| Transfer without ordering any network | 19,605.250 | 19,583.625 |
| Order and local code, no template | 18,079.000 | 18,059.000 |
| Original order and local code | 17,977.125 | 17,956.375 |
| Coarser transfer after validation | 16,445.625 | 17,032.750 |
| Coarser local after validation | 14,754.875 | 15,337.125 |
| Exact transfer | 53,335.125 | 53,327.875 |
| Exact local | 51,644.875 | 51,633.500 |
| Existing general lossless archive | 44,647.125 | 44,650.500 |

The previous writer used a different approximation under the same 0.5% error budget. It supplies historical context. The equal-reconstruction controls isolate the contribution of transfer. Of 24 layers in each panel, 14 selected lifting. Compared with direct refinement alone, choosing the layout saved 42.75 and 40.875 bytes. The mean relative Frobenius coefficient error in the original panel went from 98.08% with just the scaled predictor to 31.32% with coarse residual quotients, then 8.13%, 1.98%, 0.479% and 0.077% with 2, 4, 6 and 8 refinement planes. These are reconstruction diagnostics, not predictive guarantees.

## What the controls show

Before any test scoring, the [protocol](PROTOCOL.md) fixed two primary nulls. Each of the 99 draws (93101–93199) kept the full eight-recipient panel together. For weights, shuffle entries within every output column of every aligned donor, then learn a new library, sign template and all recipient gains. For images, break the pairing of recipient probe rows with reference rows before assignment and refit all gains. These controls preserve the marginal weights or responses respectively. The axes diagnostic coherently permutes the template's hidden axes while keeping its own function up to unit order. The recipient order remains fixed in this diagnostic. Refit the coding layout and all Rice parameters in every arm. Decode every generated program and check it against the target arrays.

| Panel mean standalone bytes | Original fits | New fits |
|---|---:|---:|
| Actual transfer | 19,667.375 | 19,650.750 |
| Shuffle incoming weights | 19,706.763 | 19,686.039 |
| Shuffle calibration pairing | 19,701.520 | 19,680.809 |
| Permute template axes | 19,706.910 | 19,686.399 |
| Rematch from a new scrambled reference | 19,695.295 | 19,673.298 |
| Rematch shuffled donors to the genuine reference | 19,697.891 | 19,676.179 |

Both planned controls cost more on all 99 draws in each panel. The primary statistic is the **panel mean**, with inclusive lower-tail rank $(1+\#\{T_b\le T_{obs}\})/100$. Both original raw p values are 0.01. Bonferroni correction for the two planned comparisons gives 0.02 each. The new fits repeat the same ranking. The mean savings have the same sign for each of the 16 recipients versus both controls. These are conditional comparisons against specific shuffles, whose interpretation depends on exchangeability under the selected null. They do not estimate the probability that the model will transfer to another task.

**Two exploratory challenges.** First, random weights can acquire correlations when a matching algorithm selects them for similarity. We therefore shuffled the original weights *before* matching (94201–94299). We refit every map against the first randomized donor in one variant. In a second we kept the original reference for matching and randomized the four donors supplying the template. Mean savings fell to 27.92 and 30.52 bytes in the original panel, and 22.55 and 25.43 in the repeat. All four observed codes were shorter than all 99 corresponding panel means. These endpoints are exploratory. The [full rematching logs](results/rematch0.json.gz) are separate from the planned shuffles.

Second, forming the signed average directly from aligned donor weights without compiling them first changed only 9 of 12,928 signs in the original panel and 10 in the repeat. Its lengths were 19,667.250 and 19,650.875 bytes. This essentially ties the compiled version. Savings over shuffling establish that a weak cross-network predictor is present. They provide little evidence for transfer of a specific high-level program. The distinguishable signals here are the utility of matching versus mismatching the weights, the utility of hierarchical coding of corrections, and the cost of transmitting the transferred computation.

## Accuracy and limitations

The original 64 → 96 → 64 → 10 float32 ReLU MLPs used donor seeds 75101–75104 and recipient seeds 75201–75208. The second group used 76101–76104 and 76201–76208, trained for 70 epochs with the same validation-based checkpoint rule. Donors and recipients used disjoint training (582 and 585) and validation rows (133 and 134). The 357 test images are disjoint from both. The [row manifest](../primitive_transfer/results/splits.json) is checked on every run, including minimum cross-block Euclidean pixel distance above 10 and disjoint row IDs. Probe inputs come from donor training images, with no validation/test or label input to the matcher. Writer identities are unavailable. All seeds share the same example split, which was also used in previous studies. This tests initialization robustness on one task. The repeated predictions do not supply thousands of independent replications.

The primary step $2^{-11}$ passed validation on all recipients. Starting with $2^{-9}$ in the secondary condition, we halved the step until relative joint Frobenius error ≤ 0.5%, unchanged validation decisions and at most 0.001 nats added mean validation log loss. Two new recipients required refinement (76204 to 11 fractional bits and 76207 to 10). Test scoring came after freezing the target and code paths. A predictive pass on a given split requires no accuracy loss and at most 0.001 nats mean extra negative log likelihood. It allows individual class changes. Every control uses the same frozen target and therefore has the same scores.

| Ordinary metric | Original dense | Original primary | New dense | New primary |
|---|---:|---:|---:|---:|
| Accuracy | 86.765% | 86.765% | 86.520% | 86.555% |
| Mean NLL | 0.704180 | 0.704235 | 0.685690 | 0.685713 |
| Expected calibration error | 0.070803 | 0.070810 | 0.064848 | 0.065019 |
| Mean worst-class recall | 0.711806 | 0.711806 | 0.697917 | 0.697917 |
| Mean errors with ≥90% confidence | 15.5 | 15.5 | 14.625 | 14.625 |
| Mean 99th percentile loss | 12.3267 | 12.3294 | 11.8118 | 11.8133 |
| Changed decisions / 2,856 | — | 0 | — | 2 |
| Models passing / 8 | — | 8 | — | 8 |

Primary error averaged 0.0770% and 0.0780%. The maximum ordinary per-model NLL increases were 0.000146 and 0.000165. The two changed ordinary decisions together added one correct answer. The coarse programs passed on all 16 ordinary evaluations, changing one class per panel. A one-column left shift exposed a limitation. The original and repeat primary panels passed on 6/8 and 7/8 models, with 2 and 1 changed classes, while the coarse panels passed on 6/8 and 2/8. Shifted source accuracy was already 39.36% and 38.80%. Exact correction restored all weights, biases and logits under both conditions. The full records include confidence, high-loss quantiles, error-detection AUROC and recalls. No conclusion about other architectures, new writers, rare genomic mechanisms or shifts beyond this one follows.

## Reproduction

The exports are opt-in. The existing neutral writer and defaults are unchanged. The benchmark uses Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and ReportLab 4.4.10 for the brief. All expensive array operations are vectorized. From the repository root, decoding a stored program needs only the code and one ZIP.

```bash
nohup python3 - <<'PY'
from zipfile import ZipFile
from san.hasa import decode_residual
with ZipFile("benchmarks/residual_transfer/results/75201.zip") as z:
    model = decode_residual(z.read("primary.rtp"))
    exact = decode_residual(z.read("exact.rtp"))
    prefix = decode_residual(z.read("primary.rtp"), planes=4)
print([w.shape for w in model.weights])
PY
```

Reproduce all checkpoint fits, codes and scores, including the two follow-up nulls, in a temporary directory.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p test_residual_transfer.py
nohup python3 -m benchmarks.residual_transfer.prepare "$out"
for offset in 0 1000; do
    nohup python3 -m benchmarks.residual_transfer.study "$out" "$offset"
done
nohup python3 -m benchmarks.residual_transfer.score "$out"
for offset in 0 1000; do
    nohup python3 -m benchmarks.residual_transfer.rematch "$out" "$offset"
done
nohup diff -qr -x timing.json benchmarks/residual_transfer/results "$out"
nohup python3 benchmarks/residual_transfer/brief.py
```

The full same-host rerun of the planned study reproduced the fresh checkpoint archive, all targets and maps, program bundles, bills, all three original shuffle panels and prediction scores byte for byte. Timing samples are intentionally excluded. The two follow-up nulls were evaluated separately. Five new tests cover signed lifting, planted positive transfer, progress, invalid inputs, ordering and exact recovery. All 66 local tests passed. In the first evaluation run, median primary encoding and decoding took 3.29 and 3.75 ms, respectively, after template construction. Peak evaluation process memory was approximately 160 MiB. Timings depend on host load.

**Goal.** Find paid computations shared across independently trained networks that improve total storage at a fixed predictive tolerance.

**Where this stopped.** The standalone signed template fails the practical test on this panel. Its signs cost one bit per weight to transmit. Matching costs more than the savings even if the template is shared. General claims about shared nonlinear modules are deferred.

**Clue.** The last layer saves 7.5 correction bytes from just 640 weights. The two larger matrices save 18.25 and 12 bytes from 6,144 weights each. The output layer has the largest gain per coefficient.

**Likely next test.** Predict only the output layer using features reconstructed from already paid recipient weights. Charge any learned predictor and additional indexing. Retain the local encoding whenever it is shorter. Reconsider transfer for deployment only if this variant beats both the local byte count and matched remapping controls on fresh data with the same predictive gates.

**Follow-up.** [Causal recipient prediction](../recipient_transfer/README.md) reconstructs a predictor from the stored middle matrix without a donor map or template. A 24-model archive with the compact decoder saved 270 bytes at fine precision. A single recipient could not repay the decoder cost.
