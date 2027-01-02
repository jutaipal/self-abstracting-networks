# Can two partial responses predict the whole?

[Illustrated research brief](Predicting_the_whole.pdf) · [Protocol](PROTOCOL.md) · [Prediction results](results/performance.json) · [Exact byte counts](results/costs.json) · [Independent replay and controls](results/audit.json)

[2 January follow-up on the compositional theory](MARGIN_AUDIT.md) · Checking the quarter of cases with the closest predicted scores found 121 of 125 changed decisions in A and 109 of 109 in B. Most squared score error lay outside that group.

1 January 2027 · SAN `math-graph-rank-splits` · J. Taipale and Codex (GPT-6) · CPU pilot on archived float32 classifiers. Baseline [010c79bc](https://github.com/jutaipal/self-abstracting-networks/commit/010c79bc827f408ed91588555f237597a4ca80ae) · [locked results](https://github.com/jutaipal/self-abstracting-networks/commit/0a1ee607991c758a70640e4d87de00f01d57dfb3). SHA-256 of `costs.json` is `3a284dec49b4deb4cffe927483225904a467fe15fea21ee5fcc6caa3b4dc3aea`.

**Finding.** Given two sets of digit scores, two nonlinear features predicted the remaining error after a fixed correction better than a linear readout in all 16 trained recipients on the centre split. Their predictions alone changed 125 of 2,856 decisions in group A. Storing the uncertainty that remained recovered every original float32 score. This saved 5.45% against a direct compressed score stream when both sets of scores were already available. Linear coding saved more on this short stream. Sending the parts, or retaining a network to produce them, erased the saving.

## What the predictor sees

The [earlier reconstruction](../continuous_transfer/README.md) had access to internal signals. Here [the measurement procedure](panels.py) runs the classifier separately on each masked image and the whole. The predictor receives only the two part vectors and its fixed calibration. Labels are used to evaluate the new predictor, never to fit it. Fitting the original digit networks did use labels. Scores for the whole are needed on calibration data and by the evaluator and lossless encoder.

Let $A,B,W$ denote the ten pre-softmax scores of the parts and whole. The offset per network and digit is $\beta=\operatorname{mean}_{\rm train}(W-A-B)$. Subtracting a fixed blank response from the sum and then fitting the mean error gives exactly the same constant because the blank cancels. The target is the residual after this correction.

$$
r=W-A-B-\beta,\qquad
\widehat W=A+B+\beta+(X-\overline X_{\rm train})Q.
$$

The offset-only predictor is optimal among constant corrections for training squared error. With population squared loss the best possible remaining predictor is the conditional mean of $r$ given the two scores. Any variation left at fixed scores is irreducible for a deterministic predictor. This experiment estimates an achievable error, without identifying that lower bound. In particular, a large reduction in average squared error does not ensure that the two leading scores preserve their order.

**Search.** [dictionary.py](dictionary.py) calls SAN's urH-ASA term writer and prefix abstractor. Each round enumerates expressions with up to two operations on a 5 × 5 integer grid from −2 to 2, with a 20,000-trial limit. Supplied operations are absolute value, positive part, addition, subtraction, multiplication and maximum. We remove duplicate grid behaviours and directions already spanned by the intercept, inputs and retained features. This empirical equivalence can miss distinctions away from the grid. A continuous adapter ranks the candidates by mean validation error of a ridge regression across four donor networks. The winning term is available as a primitive in the next round. The [search trace](results/search.json.gz) includes every candidate evaluated by regression.

For each digit let $a=A_j/8, b=B_j/8$. The regression receives both sets of scores and the following ten-element blocks. Products act within a digit. The regression can mix information across digits.

| Mask and complement | Candidates in rounds 1 and 2 | First | Second, expanded |
|---|---:|---|---|
| Central 4 × 4 | 35, 90 | a(a+b) | ab(a+b) |
| Top half | 35, 27 | ab | a²b |
| Checkerboard | 35, 89 | max(a,ab) | a(a−b) |

The centre second term uses the first with exchanged operands. The [six expressions](results/dictionary.json) took 103 prefix bits both before and after the additional abstraction pass. The decoder pays for its own expanded instructions below. We supplied the primitive set, scaling and regression family. This run did not optimise graph versus maths prices or infer a hidden architecture. There is no change to H-ASA defaults.

**Calibration.** Freeze the formulas, fit a new matrix in each recipient and select a common penalty per panel, split and variant by validation error after quantisation. Ridge coefficients are 0.003, 0.03 or 0.3 times the mean Gram diagonal. Store a float32 intercept absorbing feature centring, a float32 step per model and signed 8-bit coefficients at max absolute coefficient divided by 127 with a floor of 1e−10. See [calibration](results/calibration.json) and [actual rule bytes](results/rules.json.gz).

## Sampling, leakage and prediction

We reuse scikit-learn's 8 × 8 digits and pre-existing checkpoints. Four donors (75101–75104, 64→96→64→10) used 582 training and 133 validation examples. Each recipient panel used 585 calibration, 134 validation and 357 test images. Group A (`trained`, 81101–81108) has widths 64→72→48→32→10. Group B (`exchanged`, 77201–77208) has widths 64→96→64→10. Four shuffled-label networks (81201–81204) use group A's design.

Within each partition the five sets have disjoint image IDs and minimum raw Euclidean distance 10.10. See the [split construction](../primitive_transfer/fit.py) and [role exchange](../recipient_transfer/prepare.py). Group B exchanges target training and test images with A. Donors remain separate. The two test sets differ but images have other roles across panels, models share stimuli, handwriting sources are not independently held out, and earlier studies examined these images. These are generalisation checks within a reused corpus. The centre split was selected using the previous study. No results are pooled as independent replications.

### Predictions before sending any corrections

Skill is one minus the ratio of summed squared score error to the offset-only error, using held-out rows. A change means a different winning digit from the intact network. Correctness and log loss use the actual digit. Each group has 2,856 decisions on 357 images.

| Group and rule | MSE | Skill | Changed | Correct | Lost / gained | Log loss | 99th percentile | True probability below 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A, intact | 0 | — | 0 | 2,445 | 0 / 0 | 0.753 | 12.18 | 163 |
| A, fixed | 3.760 | 0 | 341 | 2,263 | 216 / 34 | 0.803 | 8.49 | 128 |
| A, linear | 0.880 | 76.58% | 156 | 2,411 | 66 / 32 | 0.756 | 11.96 | 151 |
| A, first term | 0.702 | 81.33% | 131 | 2,419 | 53 / 27 | 0.766 | 12.76 | 157 |
| A, both terms | 0.629 | 83.28% | 125 | 2,424 | 51 / 30 | 0.775 | 13.16 | 158 |
| B, intact | 0 | — | 0 | 2,632 | 0 / 0 | 0.245 | 3.87 | 19 |
| B, fixed | 2.378 | 0 | 234 | 2,491 | 176 / 35 | 0.386 | 4.29 | 22 |
| B, linear | 0.540 | 77.29% | 114 | 2,588 | 70 / 26 | 0.285 | 4.18 | 21 |
| B, first term | 0.440 | 81.51% | 113 | 2,601 | 62 / 31 | 0.272 | 3.96 | 23 |
| B, both terms | 0.407 | 82.89% | 109 | 2,595 | 65 / 28 | 0.280 | 4.19 | 25 |

The two-term rule affected at least one network on 70 images in A and 66 in B. In A, a further 44 changes replaced one wrong answer with another. Worst class recall fell from 70.49% to 69.79%. The tail log loss increased in both panels. The illustrated zero and four are test rows 175 and 231 (zero-based) in network 81101. [A](results/trained.json.gz), [B](results/exchanged.json.gz) and [shuffled](results/permuted.json.gz) contain decisions, labels, per-network and class results, and hashes of input and output arrays.

### Falsification

- Top versus bottom yielded 78.3% and 81.6% skill in A and B. Checkerboard yielded 68.3% and 68.8%. Applying the top–bottom rule and its entire calibration unchanged to left–right gave negative skill of about −96% and −124% relative to the corresponding transferred offset. This probes the combined transfer of features and coefficients.
- [99 permutations](results/permutations.json.gz) shuffle predicted corrections across images, preserving all ten channels and all models together for each permutation (45001–45099). Both centre panels beat every shuffle relative to either fixed or linear predictions, giving a one-sided rank of 0.01. This measures alignment under image exchangeability. The tests are related and exploratory.
- **Shuffled training labels also give rank 0.01.** With four such networks the two terms remove 46.34% of the offset error versus 44.88% for linear, change 640 of 1,428 decisions and give 177 correct. Shared structure in the computation survives scrambled labels. Predictability alone cannot establish task-specific knowledge or a biological mechanism.
- A generic product ab achieves 81.12% and 81.41% skill. Adding (a−b)² gives 82.59% and 82.70%. The learned features have a small advantage over this particular quadratic control. Restricting all connections to their own digit lowers the two-term skill to 54.16% and 54.40%.

## Full description length under explicit decoder assumptions

The object here is a fixed table of ten float32 scores for each image and model. A split is coded on its own. The same whole-image table occurs in each split, so adding their savings would count the same information repeatedly. Each entry is a measured byte total. Multiply by eight for bits. Python, NumPy, zlib, the module loader, little-endian IEEE arithmetic, the ten-column convention and the agreed decoding task are shared. The cost includes all required application-specific reader source, zlib level 9 with a four-byte length per module, counted once per archive. No donor, training set, optimisation code or original weights are needed to decode a conditional score table with matching side inputs. These are costs of specified codecs, with no claim of optimality across description languages.

| Centre score archive | A, bytes | B, bytes |
|---|---:|---:|
| Literal float32 with eight-byte framing | 114,248 | 114,248 |
| Bit planes with Deflate and a free reader | 101,640 | 101,246 |
| Best of five direct PFX1 levels | 96,445 | 96,164 |
| Direct LS01 | 95,824 | 95,619 |
| Fixed correction, given parts | 91,714 | 90,350 |
| Linear, given parts | **89,790** | **88,431** |
| Product, given parts | 90,078 | 88,788 |
| First term, given parts | 90,045 | 88,770 |
| Two terms, given parts | 90,602 | 89,456 |
| Two terms with local nonlinear connections, given parts | 90,090 | 88,669 |
| Two terms, including both part streams | 279,800 | 278,782 |

Group A direct LS01 costs 94,799 bytes plus a 1,025-byte reader. The two-term predictor costs 3,568 bytes for the rule and fitted calibration, 85,119 for the conditional float stream and 1,915 for both readers. Linear costs 1,956 + 85,919 + 1,915. Saving 800 correction bytes failed to cover the 1,612 additional rule bytes. The [restricted readout follow-up](FOLLOWUP.md) reduced the cost by 512 bytes, still short of linear. For shuffled labels the two-term conditional archive cost 49,652 bytes versus 48,603 direct. See [sparse controls](results/sparse.json) and [ledger](results/costs.json).

**Side information.** Sending the two centre part streams costs another 189,198 bytes in A, including two 32-bit lengths. To generate part scores from pixels on demand would require the network or a substitute. The network alone costs 269,320 bytes in A with a PFX1 reader. Adding the two-term archive gives 359,922, even though the network can already regenerate the whole responses from those images. No compression of the network was demonstrated.

**Exact format.** [part_rule.predict](../../san/hasa/part_rule.py) takes a rule and a float32 tensor with shape (models, examples, 2, 10). Its result depends only on each pair and the calibrated rule. [part_rule.restore](../../san/hasa/part_rule.py) additionally takes the encoded correction within a packet. The conditional packet begins with a little-endian uint16 rule length. The rule starts with one byte each for readout mode and expression count. Prefix tags 0 and 1 identify the operands and 2–7 follow the operation order above. The remaining fields are float32 intercepts, then for fitted readouts float32 steps and int8 coefficients. Prefix instructions and coefficients are paid for even when the expressions were previously discovered.

[LS01](../../san/hasa/logit_stream.py) sends a four-byte tag, two uint16 dimensions and a uint8 scale. It packs all 21 low bits per float verbatim and entropy-codes the ordered 11 high bits with integer rANS, including its final state. A discretised logistic distribution uses an 18-bit frequency total with at least one count per symbol. Its centre is the prediction rounded to eighths and clipped, or zero for direct coding. The conditional scale is validation RMSE times √3/π rounded to sixteenths. The direct encoder can try up to 17 scales on the transmitted table and sends its chosen scale. This codes the original bits conditionally, avoiding rounding from subtracting and re-adding floats. Exact replay requires matching part values and numerical conventions. Checksums are in the experimental ledger, outside the payload. The protocol assumes reliable inputs and transport.

### Exploratory test of longer streams

[Before this test](LENGTH.md) the observed marginal savings predicted that two terms would beat linear at 720 views for A and 981 for B, assuming constant rates. We generated a zero-padded one-column shift in each direction plus the original. We kept a family only if every view was farther than 10 from every calibration, donor training or validation image. All 357 families passed per group. No fitting on shifted views. These are 1,071 correlated views per model. The original 357 images are the units of replication.

| Exact stream | A, bytes | B, bytes |
|---|---:|---:|
| Direct | 285,182 | 285,012 |
| Linear, given parts | 267,408 | 264,233 |
| Product, given parts | 267,281 | 263,210 |
| First learned term, given parts | **267,106** | **263,084** |
| Both learned terms, given parts | 267,403 | 264,561 |
| Extra cost to send parts | 568,138 | 566,884 |

The two-term prediction beat linear by just 5 bytes in A and lost by 328 in B. The constant-rate extrapolation failed in B. The first term saved 302 and 1,149 bytes against linear, but only 175 and 126 against the product. Before correction it changed 1,255 and 970 decisions, against 1,226 and 952 for both terms. See [views and decisions](results/views.json.gz) and [matched controls](results/comparison.json). Treat the ordering as exploratory because these follow-ups and comparison choices used the same corpus.

## Verification

[Regression tests](../../tests/test_part_residuals.py) cover the two resolved incidents [PRS-01 and PRS-02](../../BUGS.md), dictionary restoration, signed zero and arbitrary float bit patterns, truncated packets, case isolation, intercept centring and known synthetic interactions. The archived response-only programs and independent in-memory discovery agreed. A clean rerun reproduced all 44 result files byte for byte. All 96 scoped neural and graph tests passed, including the five new ones. No change to the original training procedure, weight defaults or prior results.

For a short replay from the repository root, only the saved streams are read. No classifier is run.

```sh
nohup python3 - <<'PY'
from pathlib import Path
from benchmarks.part_residuals.audit import parts
from san.hasa import logit_stream, part_rule
root = Path("benchmarks/part_residuals/results")
for group in ("trained", "exchanged", "permuted"):
    side = parts((root / f"{group}_parts.bin").read_bytes())
    direct = logit_stream.decode((root / f"{group}_direct.bin").read_bytes())
    packet = (root / f"{group}_writer.bin").read_bytes()
    prediction = part_rule.predict(packet[2:2+int.from_bytes(packet[:2], 'little')], side)
    exact = part_rule.restore(packet, side)
    assert direct.tobytes() == exact.tobytes()
    print(group, exact.shape, int((prediction.argmax(2) != exact.argmax(2)).sum()))
PY
```

For the complete experiment, run from the research checkout with its archived donor and recipient files. This run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, a C11 compiler invoked as gcc with -O2, and ReportLab 4.4.10 for the PDF.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_part_residuals.py'
for stage in dictionary calibrate score ledger sparse audit length compare
do
    nohup python3 -m "benchmarks.part_residuals.$stage" "$out"
done
diff -rq benchmarks/part_residuals/results "$out"
nohup python3 -m benchmarks.part_residuals.report
nohup python3 -m benchmarks.part_residuals.report "$out/Predicting-the-whole.pdf"
```

## Remaining question

- **Goal.** Recover the responses of new whole images from two cheaper, independently available measurements while preserving decisions.
- **Where I stopped.** The tested rule alone fails the decision criterion. Full recovery needs information from the whole. An advantage over direct coding with both inputs charged was disproven for these streams. Whether a different predictor suffices is open.
- **Clues toward a solution.** The error reduction is consistent across architectures for the centre split. A generic product comes close. Transfer across mask orientations fails and shuffled labels retain some structure. No evidence here identifies a unique underlying circuit.
- **Likely unlock.** Freeze the one-term and product controls and test truly new image sources. Look for pairs whose partial responses coincide within a specified measurement precision but whose whole decisions disagree. Such cases give a direct lower bound on unavoidable errors at that precision. Require a full byte advantage against linear and product controls with all necessary inputs charged before replacing the present baselines.
