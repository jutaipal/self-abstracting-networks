# What changes when the two halves of a digit meet?

[Four-page research brief](Response_interactions.pdf) · [Frozen protocol](PROTOCOL.md) · [Numerical results](results/summary.json) · [Reader](../../san/hasa/switch_reader.py) · [Tests](../../tests/test_nonlinear_transfer.py)

1 January 2027 · J. Taipale and Codex (GPT-6) · `math-graph-rank-splits` · [Input archive](../weighted_translation/return_code/README.md) at `f8a8145d`. The [protocol and urHASA import](https://github.com/jutaipal/self-abstracting-networks/commit/7bf504a23443ae0573268a71071581fc799210f4) preceded [donor selection](https://github.com/jutaipal/self-abstracting-networks/commit/eab7b8aabd04f698fe934bfdb73a381e125b2a27), [primary results](https://github.com/jutaipal/self-abstracting-networks/commit/670a4011d786011cda8d8c2e5e26a6996640743c), [exploratory interventions](https://github.com/jutaipal/self-abstracting-networks/commit/a50788a5f4890cf7207540d216d22e95007085b1) and [size controls](https://github.com/jutaipal/self-abstracting-networks/commit/34fed09ef7156a2c6498711c2f5823c86df8dacb). The urHASA package came unmodified from `ca7363118b29ec026e904b8330c341d5e371616e` on the urHASA branch. No existing API defaults changed.

**Main finding.** A reusable operation survived a graph and equation round trip. It helped under a particular bound on the number of gates. No coding advantage survived comparison with direct float32 coding. Separately, making a digit classifier add its responses to two halves changed 527 of 8,568 choices. The nominal asymmetry between negative and positive interactions largely disappeared when we matched the size of the changes.

## What is actually computed?

The original 64 → 96 → 64 → 10 network is a directed computation graph. Each hidden stage forms weighted sums, adds a bias and passes only positive values. The output stage is affine. The earlier compiler shares signed partial sums inside the linear maps. This experiment measures the activity that passes **through** the two threshold layers. It keeps the original learned weights. The resulting two-input truth tables describe responses on particular interventions. They do not replace entire neurons on arbitrary continuous inputs.

For each of four donors (75101–75104), [discovery](discover.py) calls the existing [H-ASA orchestrator](../weighted_translation/study.py) three times. The (graph, math) prices are (1,16), (16,1), then (1,16). Each later translation takes only the immediately preceding program as its model input. Synthetic checks use seed 981031 and 65,536 confirmation examples on logit zero. We also check parameter bytes after reversal and identical graph bytes on return. The decoder needs no images or donor checkpoints. The graph itself is transient.

Activate all 2,016 unordered pairs of pixels at unit intensity against a blank field. For each unit measure the positive-state bit in the order blank, second pixel, first pixel, both. Number the table by $t=f_{00}+2f_{01}+4f_{10}+8f_{11}$. The two-input experiment, threshold, binary alphabet and NAND gate are supplied. [UrHASA](../../san/hasa/urhasa) searches the observed source operations for short executable translations into NAND expressions. It is never given a circuit for XOR. All emitted expressions are evaluated on all four assignments and checked against the measured tables.

In layer one a linear drive satisfies $z_{00}+z_{11}=z_{10}+z_{01}$. On both diagonal corners the drive cannot be strictly positive while the other two are nonpositive, or vice versa. This excludes XOR and equivalence, tables 6 and 9. Exactly the other 14 tables occurred. Nonlinear first-layer responses break the equality for layer two, which showed all 16. Both extra tables were observed at layer two before fitting its writer. Regenerating their expressions is a translation task with measured semantics.

| Forward search | Tables covered | Candidate applications | Writer bits |
|---|---:|---:|---:|
| First layer, initial | 14 / 14 | 84 | 161 |
| First layer, learn inversion | 14 / 14 | 138 cumulative | 143 |
| Second layer, restored inversion | 16 / 16 | 121 | 185 |
| Second layer, fresh single pass | 15 / 16 | 84 | 207 |
| Second layer, fresh self-abstraction | 16 / 16 | 205 cumulative | 185 |
| Second layer, fresh with six gates | 16 / 16 | 95 | 233 |

The first writer defined $N(x,x)=1-x$. We serialized it before reversing prices, restored it with `Writer.decode`, then called `transfer` on the second-layer language. The cold single pass missed NOR (table 1). The ceiling of five gates was explored on the possible tables in development. All searches have a 256-application budget, with up to four rounds when self-abstraction is enabled. The warm path requires 138 + 121 applications if the first writer must be built. The six-gate control refutes a general speed claim. Hierarchy here has one reusable definition. A larger autonomous language and benefits specifically attributable to shifting the prices remain unproved.

## Exact transmission experiment

The dictionary supplies ten operations of nonzero mixed difference, tried on six ordered pairs of distinct nonblank response slots. Four-fold leave-one-donor-out sign-stream size chooses among those 60 candidates. See [all rules, attempts, gates and scores](results/donors.json.gz). An existing checkpoint loader also verifies hashes of co-stored targets. Only the four donor networks enter discovery, rule ranking and probability calibration.

The winner is rule bytes `02 01 03 07`, NAND of the second-pixel and joint flags. Its eight probability numerators are 132, 141, 149, 159, 175, 183, 207 and 199 out of 256. This gate was already in the supplied basis. Complementing all its outputs leaves the centred Gram matrix unchanged, so an AND gives the same scores. A direct calculation using the first weight matrix and its biases suffices at decoding. The selected rule gives no evidence that learning inversion or visiting the graph was necessary.

For the matrix $Z$ of binary responses across pixel pairs by first-layer unit, take the strict lower triangle of $nZ^T Z-(Z^T 1)(Z^T 1)^T$. For each outgoing column multiply that matrix by its sign vector (negative float sign bit maps to +1). The sign of row $i$'s dot product predicts its bit from rows strictly earlier than $i$. A zero prediction uses probability 1/2. The confidence bin is the floor of twice the absolute dot product divided by the row norm (minimum denominator 1), capped at 7. Donor hit rates use add-one smoothing, rounding to 256ths and clipping to [128,255]. A unit test perturbs the unavailable suffix. The weight-similarity control uses centred, rounded first-layer coefficients instead of the flags.

[SW01](archive.py) retains the pooled depth-three PFX1 frequency book, all magnitudes, biases and unrelated signs. It replaces the 6,144 middle weight signs per network with a causal binary rANS stream including its final state. The 20-byte preamble has four magic bytes, four rule bytes, eight probabilities, a 16-bit permutation seed and 16-bit optional writer length. Each stored writer has a 16-bit table bitmap, 16-bit bit count and padded code. The 50 bytes of writer provenance are charged even though lookup needs only the compiled rule. The pooled header follows, then two 16-bit lengths per model, reduced body and sign stream. Integer fields use little endian. Shared Python, NumPy and SAN dense runtime are assumed. Each additional reader is billed as a 4-byte length plus zlib level 9 source, once for the collection. Encoder compute and the research process are outside this deployment MDL. These are measured costs under that convention.

| Exact collection, 24 models | Payload bytes | Reader bytes | Total bytes | Extra vs pooled |
|---|---:|---:|---:|---:|
| Direct float32, pooled PFX1 | 1,042,828 | 1,304 | 1,044,132 | 0 |
| Weight similarity | 1,042,627 | 3,071 | 1,045,698 | 1,566 |
| Joint threshold alone | 1,042,682 | 3,071 | 1,045,753 | 1,621 |
| Compiled rule only | 1,042,782 | 3,071 | 1,045,853 | 1,721 |
| Retained writers | 1,042,832 | 3,071 | 1,045,903 | 1,771 |
| XOR control | 1,043,025 | 3,071 | 1,046,096 | 1,964 |

The sign stream saves 18,432 − 18,270 = 162 bytes. Lengths (96), preamble (20) and writers (50) cost 166. The archive is already four bytes longer before the extra 1,767-byte reader. The prior SNR1 archive (1,071,695 bytes) is a weaker comparator. The ordinary weight predictor also beats the proposed nonlinear feature within SW01.

For seeds 32001–32099 we permuted first-layer correspondence in the symmetric similarity matrix, then restored strict causal order, keeping each unit's output columns together. Each draw reuses the same permutation across the 24 models. All 99 archives were encoded, with the first and last decoded as checks. Their minimum was 1,046,405 bytes and mean 1,046,430.48. The one-sided rank including the observed case is 0.01. This is evidence for informative correspondence under that null. It says nothing about advantage over direct numerical coding.

## Does the interaction change a decision?

**Sample.** The 24 independently fitted float32 recipients are seeds 75201–75208, 76201–76208 and 77201–77208. Four additional fits, 78201–78204, use permuted training labels. [Split construction](../primitive_transfer/fit.py) and [exchange](../recipient_transfer/prepare.py) enforce disjoint row IDs and Euclidean distances above 10 on the original 8 × 8 pixel scale within each split. Training and test roles change across splits. Original and repeat fits share data. Each fit sees 357 test digits. The 8,568 model–image pairs are repeated decisions on two test panels, without independent writer identities. Earlier studies used the same images and checkpoints. There is no independent population estimate.

**Exact replay.** We verified the shape, divisor, dtype and bytes of every decoded weight and bias. All 8,568 ordinary and 8,568 one-column left-shifted logit vectors were bit-identical. [Digests](results/checks.json.gz) include random-label fits. The behavioural analysis below uses double precision for interventions. Its intact decisions match float32 on every tested image. None of the edits below is part of decoding.

**Intervention.** Present blank, right half, left half and both. Let $d=h_{11}-h_{10}-h_{01}+h_{00}$, calculated separately within each unit. Remove $d$ and leave all later weights and nonlinearities intact. The additive estimate may fall below zero, so we also test clipping it to zero. There are 400,396 first-layer interactions above absolute tolerance $10^{-10}$ in 822,528 presentations. The unbounded additive edit loses 324 initially correct answers and gains 92. Some wrong predictions switch to another wrong answer.

| First-layer treatment | Correct | Choices changed | Mean activity change, L2 | Mean log loss, nats |
|---|---:|---:|---:|---:|
| Intact | 7,581 | 0 | 0 | 0.54495 |
| Additive | 7,349 | 527 | — | — |
| Additive, clipped | 7,351 | 521 | — | — |
| Remove negative interactions | 7,351 | 518 | 2.12333 | 0.61487 |
| Remove positive interactions | 7,582 | 8 | 0.03698 | 0.54451 |
| Negative edit at matched size | 7,581 | 5 | 0.03698 | 0.54486 |
| Positive edit at matched size | 7,582 | 8 | 0.03698 | 0.54451 |

**Why the direction is confounded.** For a single first-layer rectifier $h(x)=\max(0,x)$ with bias $b$ and additive input increments $u,v$, write $m=b+\min(u,0)+\min(v,0)$ and $M=b+\max(u,0)+\max(v,0)$. Then

$$
d=\operatorname{sgn}(uv)\max\big(0,\min(|u|,|v|,-m,M)\big).
$$

To see this, orient both increments upward, flipping the mixed difference once per reversed increment. With lengths $s\leq t$ the four corners become $m,m+s,m+t,m+s+t$. The increment $h(x+s)-h(x)$ is the length of the portion of $[x,x+s]$ above zero. Subtract this length at $x=m$ from that at $x=m+t$. As the threshold moves from the smallest to the largest corner, the difference rises from zero to $s$, stays at $s$ between the middle corners and falls to zero. Equivalently it is $\max(0,\min(s,-m,M))$. Restore the orientation to obtain the displayed formula. If $uv>0$, the bias is one extreme corner, so **positive interaction is bounded by $|b|$**. With zero bias only negative or zero interactions are possible. A negative interaction here does not identify a dedicated inhibitory connection.

[The check](magnitude.py) covers all 4,913 integer triples on −8 through 8 and all 959,616 first-layer unit presentations across trained and permuted-label fits. After clipping, rescale each pair of edits to the smaller Euclidean length across the 96 units of that image. Of 8,568 pairs, 8,518 retain nonzero edits. This compares two small doses and leaves direction and number of edited units unmatched. It does not establish equal sensitivity at larger doses. On random labels the initial 702 versus 23 changes become 20 versus 23 after matching, with only 175/1,428 correct in the intact model. Directional imbalance alone is a poor diagnostic of learning.

**Second layer.** Among 548,352 unit presentations on ordinary digits, 329 have the XOR pattern and 196 the reverse, spread over 502 model–image pairs. Setting active parity responses to zero cannot test silent XOR cases. The follow-up replaces both types with clipped, baseline-corrected additive responses. Zero choices change in the trained group and 95 in the random-label group. This limits a behavioural interpretation of these particular patterns. The examples in the brief use the first correct-to-wrong clipped edit and first XOR instance of 75201, indices 1459 and 1445. Unit 51 is the largest absolute interaction for that seven. The 7 → 4 change was made with the whole first layer edited.

**Exploratory transfer between images.** Cyclic nonself swaps of the entire correction use seeds 39801–39899, repeated across fits. Unrestricted swaps average 7,302.88 correct. Within-class swaps reach 7,761.98 and use true test labels by design, so cannot count as prediction. With blind Euclidean retrieval of the nearest training image, transplanting only its interaction gives 7,705 correct (89.93%). Using its whole network response gives 7,918 (92.41%). Supervised nearest neighbour gives 7,928 (92.53%). Retrieval changes the predictor and requires a reference set. There is no credit for it in the lossless comparison. These controls and the sign and size tests were added after the primary result.

## Reproduce

Use the saved checkpoints and split manifests in this checkout. CPU environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and GCC for the small C encoder. ReportLab 4.4.10 builds the PDF. No GPU, retraining, network API or downloads are needed with those dependencies. The only new reader is `san.hasa.switch_reader.decode(blob)`, returning a tuple of DenseReLU models. For a quick replay from the repository root run

```bash
nohup python3 - <<'PY'
from pathlib import Path
from san.hasa.switch_reader import decode

root = Path("benchmarks/nonlinear_transfer/results")
blob = b"".join((root / f"collection{i}.bin").read_bytes() for i in range(3))
assert len(decode(blob)) == 24
print("Decoded 24 networks")
PY
```

The complete rerun writes into a fresh directory. The four panel archives are separate audits. Only the concatenated collection and its two readers are charged together. The report reads the checked-in results after comparison.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_nonlinear_transfer.py'
for stage in freeze study specificity blind neighbor_controls magnitude; do
    nohup python3 -m "benchmarks.nonlinear_transfer.$stage" "$out"
done
diff -rq benchmarks/nonlinear_transfer/results "$out"
nohup python3 -m benchmarks.nonlinear_transfer.report
nohup python3 -m benchmarks.nonlinear_transfer.report "$out/Seeing-the-whole.pdf"
```

The separate local replay matched all 24 files byte for byte. The scoped neural and graph regression suite passed 85 checks, including the new reader and writer tests. This was a replay on the same CPU and software stack. The [summary](results/summary.json) has SHA-256 `ccda29b6ab14c3ed46c8b82621732e4afdfeff5c9759a6b4845ffa453b45b5e7`. Each panel JSON records predictions and response counts. The `specificity`, `blind`, `neighbor_controls` and `magnitude_*` compressed JSON files contain the follow-ups. The latter include per-image log loss, logit change, activity change, labels and predictions.

## Where this leaves the hypothesis

**Disproven in this pilot.** The proposed sign code beats scrambled unit correspondence. It fails the direct archive comparison. The matched intervention removes the large numerical disparity in changed decisions. A distinctive binary response by itself predicts little about whether a decision needs it.

**Goal.** Identify a transferable nonlinear computation that saves bytes or predicts an unseen intervention beyond direct analysis of weights.

**Where we stopped.** The binary response discards the distance from threshold. We tested a fixed partition, two hidden layers and one dataset. The study cannot establish benefits on another architecture, biological recordings or rare mechanisms. It does not estimate search runtime gains or calibration beyond the recorded losses.

**Clues toward a solution.** The signed overlap formula predicts the whole first-layer interaction from its two drives and bias, without a truth-table search. It does not give the second layer for free. The example on page 2 shows that several first-layer contributions can move a downstream unit across threshold.

**Likely unlock.** Freeze a representation of the continuous overlap on one architecture. Test on different input partitions and independently trained architectures, with equal-size interventions and paid residuals. Require it to beat direct evaluation of the same formula and weight similarity before attributing savings to the writer. The separate biological benchmark remains pending.
