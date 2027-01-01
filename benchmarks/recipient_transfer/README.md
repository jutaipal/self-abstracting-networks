# Recipient-derived prediction of adjacent neural computations

[Recipient_transfer.pdf](Recipient_transfer.pdf) · [Frozen design](PROTOCOL.md) · [Public codec](../../san/hasa/recipient_transfer.py) · [Raw outputs](results/) · [Measured fine archive](results/fine.bin) · [Previous experiment](../residual_transfer/README.md)

**A small gain when the rule is shared.** On 24 trained digit MLPs the recipient-only predictor saved 1,023 payload bytes relative to the same local code at fine precision. A complete compact decoder extension cost 753 bytes. The resulting archive used 547,872 bytes against 548,142 local, a saving of **270 bytes (0.049%)**. One model alone cannot repay that extension. The fine setting preserved all tested decisions, including shifted images. The principal lower-precision setting missed one ordinary accuracy gate on the exchanged split.

> OK, can you derive the transferred computation from what is already encoded in the recipient itself, and test whether it now beats local residual coding and shuffled controls at full MDL without losing predictive power?

2027-01-01 · math-graph-rank-splits · Codex, GPT-6. Base `2f86e2de5505b852da0f56ef49a6a4b37359796b`. Protocol `e5d66599ab5bfa7bc223a792e8fa38c7ece0b241`. Splits and checkpoints `4bcd5c6381f00ac3fbb2a1a44f4a826db3fae265`. Codec `35c3c27b6b420eafcdd73efda17303650f49b273`. Scoring `bab311c60a1b07f8d2878a87c5fe8df3f116135a`. Program bundles through `d9da0b620011a2c7d3b6de2c85247cf8357b2cab`. Extra shuffles and language costs `b23abfb15061b9633deed57f4f3de2ca6d819777`. Compact decoder and RC-01 `afd45e319bce278f3fa97e22d83672b69af7b93d`. Collection `647ed0dfd2c7d007492031afa682240b20112a49`. SHA-256 of the [summary](results/summary.json) is `e93be22c6f8cf240fcb5030aa75ae89923fe2e6db912df50fc618e2b9f4a9c96`.

## Deriving the predictor

In the last study, coding an entire donor template and hidden order cost more than was saved. This study asks what information the decoder can reconstruct from paid coefficients. Let A, B, C be the input, middle and output matrices in input-by-output order. A column of A and the corresponding row of B refer to the same neuron. Similarly, a column of B and the matching row of C share a neuron. The original indexing already supplies both identifications. Encode B first. To predict rows of $X=A^T$, take rows of $V=B$ as neuron profiles. To predict rows of $X=C$, use $V=B^T$. The decoder can do both without training images, class IDs, another network, an alignment map or transmitted activations.

One derivation assumes a linear relation $X\approx V\Theta$ over related units. For a prefix of rows before i, fitting a map by squared error with ridge penalty gives

$$\hat x_i=v_i(\lambda I+V_{<i}^TV_{<i})^{-1}V_{<i}^TX_{<i}.$$

Approximating the inverse by a scalar times the identity leaves a weighted sum of earlier rows. The coefficient should often decrease with the amount of evidence accumulated. This is a working model, not an identity enforced by ReLU training. The [donor measurements](results/discovery.json) motivated a simple position discount. Across the eight earlier donors, mean correlations of the centred Gram prediction with the target were 0.285 on the input side and 0.548 on the output side. Raw, undiscounted least-squares gains fell from 11.34 to 5.56 across input quartiles and from 18.70 to 8.04 on output quartiles. The code family, quantization and discount were human-readable design choices informed by this exploratory work. No donor parameters are in the primary stream.

For the fixed target lattice of precision p, $Q=\mathrm{round}(2^pW)$. Compute profiles from the decoded middle matrix, rounded to five fractional bits and clipped to ±127 in integer units. With n rows and zero-based i, define

$$h_i=\mathrm{clip}_{32767}\left(\mathrm{round}\left[\frac{2n}{4096(n+2i)}\sum_{j<i}(v_i v_j^T)x_j\right]\right).$$

Choose a nonnegative integer gain $g_i$ from earlier rows only, setting it to zero for a zero denominator. Otherwise take the nearest integer to $16\sum_{j<i}\langle x_j,h_j\rangle/\sum_{j<i}\|h_j\|^2$, clipped to 31. This follows by completing the square in the prefix squared-error objective before the final integer rounding. The residual is

$$r_i=x_i-\mathrm{round}(g_i h_i/16).$$

Integer prediction steps round half-ties toward positive infinity. Target rounding uses ties-to-even. The first prediction is zero. Given B and the residuals, the decoder has all inputs to prediction i by induction after decoding rows 0 through i−1. Adding the same prediction recovers $x_i$ exactly. This causal inverse holds even when a prediction is poor. The encoder uses a triangular matrix product, the reference decoder a sequential recurrence, and the portable decoder a row-wise dot product. A test changes every row from a cutoff onward and checks predictions through that cutoff. A zero context gives no predictive saving and costs exactly six bytes.

## What is charged

The encoder retains the [previous integer lifting, progressive Rice residual and optional float32 correction](../residual_transfer/README.md). Each matrix uses the shorter of direct and four-level average/detail coding. Each RCT1 stream includes the 20-byte dimensional header, 680 bytes of biases, **six recipe bytes** for context precision, feature shift, gain precision, gain cap, side mask and context shuffle, plus every residual including modes, padding and Rice parameters. All learned prefix gains are rederived. The two fitted-gain comparisons cost an additional two bytes each. No fallback is used by the actual predictor. The local comparator is the original unmodified RTP1 code. We checked the earlier local SHA-256 hashes for the original and repeat panels at their existing precisions.

| Mean primary bytes per recipient | Original | Repeat | Exchanged split |
|---|---:|---:|---:|
| Local RTP1 | 17,977.125 | 17,956.375 | 18,034.625 |
| Predict A only | 17,956.500 | 17,933.000 | 18,008.625 |
| Predict C only | 17,964.625 | 17,944.625 | 18,019.000 |
| Two pooled donor gains, 7 and 11 | 17,939.625 | 17,916.750 | 17,987.000 |
| Two recipient-fitted gains | 17,938.875 | 17,914.750 | 17,986.500 |
| **Learn from each decoded prefix** | **17,938.000** | **17,915.250** | **17,987.000** |
| Savings relative to local | 39.125 | 41.125 | 47.625 |
| Shuffle unit profiles | 17,983.985 | 17,963.028 | 18,041.601 |
| Shuffle individual weights | 17,984.019 | 17,963.083 | 18,041.452 |

Differences between the three gain rules are small. The result supports shared structure between adjacent layers within a network. Transmitting donor-specific gains offered no consistent additional benefit. On the original panel A saved 26.625 bytes and C saved 18.500 before the six-byte recipe. B had identical cost in both methods.

### Two-part code with a charged decoder

A common language assumption matters for gains this small. The collection comparison assumes both receivers have Python, NumPy and the existing local RTP1 implementation. A literal [additional decoder](decoder.py) for the online mode costs 1,505 UTF-8 bytes, or 753 bytes with zlib level 9 and a four-byte length. Its full source is in the archive. The reader checks it against trusted local code and does not execute archive contents. Both archives pay 104 framing bytes, eight for type and count and four per payload. The [collection test](bundle.py) builds and reads both representations and compares all parameters. The result is conditional on the specified common interfaces and description language. It is not a universal complexity bound.

| Collection of 24, actual bytes | Local | Recipient-only with compact decoder | Saving |
|---|---:|---:|---:|
| Primary, 11 fractional bits | 431,849 | 431,579 | 270 |
| Fine, 14 fractional bits | 548,142 | 547,872 | 270 |

If the rule is installed, each fine payload saves 22–64 bytes, mean 42.625. Charging the compact decoder once per **single** model loses 710.375 bytes on average. Paying once per eight-model panel also loses. The cumulative saving first exceeds 753 bytes at model 19 in the archived order. A larger [reference decoder](cost.py), including checks and other experimental modes, costs 1,724 bytes compressed, yielding a **701-byte loss** for the same 24 models. The full module with encoder costs 2,995. Both estimates use the same local implementation for shared operations. The extra decoding language is part of the result.

## Controls, leakage and prediction checks

**Sample design.** Every MLP has widths 64 → 96 → 64 → 10 with two ReLU layers. The original and repeated seeds are 75201–75208 and 76201–76208. Each uses 585 training, 134 validation and 357 ordinary test rows. The eight new fits (77201–77208) exchange the original test block with the first 357 recipient training rows. All five blocks including donor training and validation remain disjoint within each study, with minimum cross-block pixel distance 10.0995. The [manifest](results/splits.json.gz) lists all row IDs. The new test images were used for fitting other models in earlier work. The models share data within panels, handwriting author identities are unavailable, and the two splits reuse examples in different roles. Repeated decisions measure fidelity, not independent samples. Data from the earlier donors (75101–75104, 76101–76104) informed the predictor family. Reuse of the old test set limits inference. Cross-task and biological transfer remain untested.

**Randomization.** For each pair of comparisons, IDs 1–99 permute both axes of the reconstructed middle matrix, retaining complete profiles up to reindexing. IDs 100–198 independently permute entries within columns. PCG64 seed 98000 + ID defines each draw, applied consistently to a whole panel. Only the context for prediction is shuffled. Stored middle bytes and reconstructed targets are unchanged. Every predictor relearns its gains and reprices all residuals. Every randomized stream was decoded and compared to the same target arrays. The null may also take local coding for free on each recipient. In the three real-label panels the best such control was local coding throughout.

The prespecified statistic was mean primary bytes for the first eight recipients. In neither family did any of 99 controls equal or beat the observed mean. The one-sided rank $(1+\#\{T_b\le T_{obs}\})/100$ gives 0.01, or **0.02 after Bonferroni correction for two comparisons**. Both repetitions yielded the same ranks. These measure separation from the specified conditional randomizations under their exchangeability assumptions. They are not population significance tests for all neural networks. The finer-lattice shuffles and the pooled framed collection comparison are follow-ups. For the fine archive, even giving each shuffle the decoder and the choice of local coding for free gave 548,142 bytes in every draw against 547,872 observed. See the [fine controls](results/fine_controls.json) and [bundle audit](results/bundle.json).

**Training control.** Four additional fits with permuted labels and ordinary validation early stopping (78201–78204) lost 6.25 bytes on average. None beat local. They stopped at epochs 10, 2, 2 and 1. A post hoc comparison therefore held initialization, split, optimizer, minibatches and training duration fixed. At each genuine model's selected epoch, the eight genuine fits saved 47.625 bytes on average against 19.125 after permuting training labels. All eight paired differences favoured real labels. At epoch 70 the means were 57 and 33.125. Training on random labels also induces compressible correlations. The experiment cannot identify learned semantic content from the size difference alone. See [matched trajectories](results/matched.json.gz).

**Predictive gate.** Freeze the lowest tested precision at or above each setting with ≤0.5% joint relative weight error, unchanged validation decisions and ≤0.001 nats additional mean validation log loss. Test passes require no accuracy loss and ≤0.001 nats extra mean test loss per network. Never change the chosen representation after inspection of test predictions. Report every setting including the unsuccessful ones. The local and predicted codes have identical decoded weights at each precision, so any drift against float32 comes from rounding.

| Mode | Mean payload, bytes | Ordinary passes | Shift passes | Changed classes, ordinary / shifted |
|---|---:|---:|---:|---:|
| Coarse, start at 9 | 14,925.2 | 23/24 | 12/24 | 3 / 27 |
| Primary, 11 | 17,946.8 | 23/24 | 21/24 | 3 / 4 |
| Fine, 14 | 22,792.3 | 24/24 | 24/24 | 0 / 0 |
| Exact float32 | 51,611.2 | 24/24 | 24/24 | 0 / 0 |

All original primary models passed. The repeat changed two ordinary classes and gained one correct answer in total. On the new split model 77201 lost one correct answer on test index 112. The **fine** alternative was fixed in the protocol. Mean relative weight error was below 0.010% in all three panels. Ordinary accuracy stayed 86.765%, 86.520% and 92.157%, respectively. Worst individual mean NLL increase was below 0.000027 nats on ordinary images and 0.000238 on shifted images. Fine rounding leaves logits slightly changed. Exact mode restores all float32 parameters and logits but the existing general lossless archive remains smaller.

| Fine, ordinary | Original | Repeat | Exchanged split |
|---|---:|---:|---:|
| Mean NLL | 0.704174 | 0.685685 | 0.244984 |
| Mean worst class recall | 0.711806 | 0.697917 | 0.797359 |
| Calibration error | 0.070802 | 0.064847 | 0.023024 |
| Mean confident errors (≥90%) | 15.500 | 14.625 | 3.625 |

A one-pixel left shift is a stress test, not independent data. Source shifted accuracy was only 39.356%, 38.796% and 43.522%. Fidelity does not repair those errors. Per-model files include per-class recall, NLL tails, confidence, error-detection AUROC and changed indices. Median observed encoding / decoding times in the score pass were 4.60 / 7.38 ms. Peak process memory was about 160 MiB. The executable model is dense after decoding.

## Reproduce

The opt-in exports `encode_recipient`, `decode_recipient` and `fit_recipient_gains` leave existing defaults intact. The pilot expects three affine matrices with widths up to 256, input widths divisible by 16, p in 5–22 and lattice magnitudes below 2^23. Integer products and prefix sums use int64 under these limits. A valid encoder layer cannot exceed its direct Rice length because it chooses the shorter layout. The predictor is not guaranteed to shrink arbitrary models. Unsupported networks must use a different codec.

From the repository root, read the actual collection using Python 3.12 and NumPy with the study code present.

```bash
nohup python3 - <<'PY'
from pathlib import Path
from benchmarks.recipient_transfer.bundle import unpack
models = unpack(Path("benchmarks/recipient_transfer/results/fine.bin").read_bytes())
print(len(models), [w.shape for w in models[0].weights])
PY
```

For the full repeat use NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. ReportLab 4.4.10 is needed only to render the brief.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p test_recipient_transfer.py
for stage in discovery prepare study score fine_controls matched cost audit bundle; do
    nohup python3 -m "benchmarks.recipient_transfer.$stage" "$out"
done
nohup diff -qr -x timing.json benchmarks/recipient_transfer/results "$out"
nohup python3 benchmarks/recipient_transfer/brief.py
```

All 72 local tests passed. Two runs reproduced all archived outputs except timing samples byte for byte. [RC-01](../../BUGS.md) concerned the separate compact decoder. After approval the missing matrix transpose was corrected and covered by a regression test. Both readers agreed with the target arrays on 112 programs including random-label controls and the hashes of 224 ordinary and shifted logit arrays. The [compact reader](decoder.py) handles valid two-sided online streams only. The full API implements experimental modes and additional validation.

**Goal.** Convert similarities inside a trained model to useful storage savings without sacrificing its predictive quality.

**Boundary.** The compact implementation repays its own cost for this collection. The larger reference implementation fails that test. At the primary precision one additional split missed the accuracy gate. No large absolute storage gain or donor-specific high-level computation was established.

**Clue and next test.** The classifier head had the largest saving per weight. Stored middle-layer profiles predicted both neighbouring layers, even with permuted labels after enough training. Test whether this persists on a new task and a wider architecture against a stronger local autoregressive code with identical precision and an equally charged decoder. Discard the middle-first rule when the candidate's measured advantage fails to cover the language cost.
