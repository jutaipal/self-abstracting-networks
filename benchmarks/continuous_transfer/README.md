# How the parts of a digit fit together

[Illustrated research brief](Cross_layer_interactions.pdf) · [Primary protocol](PROTOCOL.md) · [Spatial follow-up](FOLLOWUP.md) · [Previous binary study](../nonlinear_transfer/README.md)

1 January 2027 · J. Taipale and Codex (GPT-6) · math-graph-rank-splits · base 3beb94aa. Stages in order were [protocol](https://github.com/jutaipal/self-abstracting-networks/commit/75b5cc5b24a3cd2e2fda2d7138d563a23d4fa315), [synthesis](https://github.com/jutaipal/self-abstracting-networks/commit/db48022696977b34fc8b083425fb70eb2ef843bc), [calibration and training](https://github.com/jutaipal/self-abstracting-networks/commit/f299f8764cc49e03f775451e5ed1a8e30524be7f), [primary results](https://github.com/jutaipal/self-abstracting-networks/commit/2e4332fc8f9cdbc23c65e06caf587943ea689339), [spatial controls and advance predictions](https://github.com/jutaipal/self-abstracting-networks/commit/14a9fb1b27123cab51247c0fe87a6eb4e647c772) and [second panel and offset check](https://github.com/jutaipal/self-abstracting-networks/commit/204901669c18471f40f8de52a6acf3f22cb7945a). No change to default weights, API or training code.

**Result.** A continuous interaction rule inferred on two hidden layers reproduced responses through a third, including three held-out spatial partitions. The rule is an identity for rectifiers in the supplied coordinates. A stored definition reduced the search count but added to the cost of exact transmission. Spatial effects on decisions repeated across panels. Subtracting a fixed response bias explained much of the apparent centre effect.

## Derivation and what the writer sees

For each layer consider a blank (0), two complementary parts (1 and 2) and the whole (12). Define $D h=h_{12}-h_1-h_2+h_0$. Write preactivation as $z=h_{prev}W+b$ and response as $h=P(z)$ where $P(x)=\max(x,0)$. Supply

- $q=z_1+z_2-z_0$, the drive predicted from the parts
- $a=h_1+h_2-h_0$, the response predicted from the parts
- $r=(D h_{prev})W$, the interaction arriving from the previous layer, initially zero.

Since $D$ annihilates the bias and commutes with right multiplication, $Dz=r$ and $z_{12}=q+r$. Hence

$$
F(q,a)=P(q)-a, \qquad D h = F(q+r,a).
$$

Induction from disjoint additive pixel inputs gives the whole response $a+D h$ at every layer. The output is affine. This applies to any such weights, including random networks. It needs access to internal signals, weights, and the system of coordinates above. Computing the whole directly is simpler if prediction is the sole objective. No evidence here establishes a unique biological factorisation or a general inference speedup.

[Induction](induce.py) uses the actual urHASA writer's bounded enumeration (`_search`), terms, definition expansion and prefix code. It uses an empirical adapter, distinct from the public free-algebra and exhaustive finite-carrier contracts. We specified the experiment, the three ports, the operator set (positive part, addition and subtraction), and the policy of retaining the first fitted term. The formula was anticipated before any test. No term or graph template is supplied to the search. It fits measured input and output tuples. The independent algebra above establishes exactness beyond them.

Use donors 75101–75104, eight donor training images split left and right, and eight evenly spaced units per image in each of the first two layers. Save all 256 tuples per layer as [exact integers](results/observations.json.gz). Float32 coefficients are integer multiples of $2^{-149}$. The denominator at hidden layer $j$ is $16\cdot2^{149j}$. Search takes place on magnitudes, including negative differences. Within a layer all candidate operations preserve the common scale. No float tolerance is applied to synthesis. The earlier geometric formula is checked on hidden responses at every depth using the local preactivation baseline, which need not equal the bias.

The [H-ASA dispatcher](../weighted_translation/study.py) runs on each donor and each newly fitted model at (graph, math) prices (1,16), then (16,1) on the previous program. We check confirmation on logit zero using the earlier 65,536 synthetic probes, all coefficient bytes, and direct graph-path extraction on recipients. The first term is saved before returning donors to literal form. The definition is recovered from [the file](results/local.txt) and offered as the first operation in the later search. The later calibration signal $r$ is measured by differencing drives. At test time it is computed recursively, without observing the whole image's hidden response. Direct evaluation runs separately as a check.

| Search | Operator limit | Applications | Result |
|---|---:|---:|---|
| First layer | 2 | 68 | $P(q)-a$ |
| Fresh, second layer | 2 | 229 | No match |
| Fresh, second layer | 3 | 1,449 | $P(q+r)-a$ |
| Retained, second layer | 2 | 149 | $F(q+r,a)$ |

[Attempts and terms](results/fit.json) and the [43-bit writer](results/writer.txt) include all search results. The common budget was 10,000 applications. None of 99 permutations of the response image blocks (40101–40199), shared across units and donors, matched within the two-operation searches. Reuse costs 217 applications including the first term. Counts depend on operator order and representation. The direct route can compute the identical inputs. There is no demonstrated advantage from switching prices itself.

## Spatial controls and tests

Fit eight new 64 → 72 → 48 → 32 → 10 models (81101–81108), plus four shuffled-training-label networks (81201–81204). [Training](train.py) gives the existing float32 optimizer a private width setting, 70 epochs and selection by validation loss. [Training traces](results/training.json.gz) and [splits](results/splits.json.gz) include the seeds, validation metrics and indexed sets. Donors and recipients use disjoint training and validation rows. Each split enforces disjoint indices and minimum Euclidean distance above 10 on the raw pixel scale across roles. Earlier work used the corpus. No independent writer identities are available.

The new panel gave 2,445 correct decisions out of 2,856. The four permuted-label models gave 172/1,428. The second panel reuses eight archived 64 → 96 → 64 → 10 fits (77201–77208), with 2,632/2,856 correct. Its 357 test indices are disjoint from those of the first panel. Training and test roles can change across panels. Repeating one image across fits or masks does not create independent images.

| Split | New, additive changes | Range for 99 shuffles | New, after offset | Earlier, additive changes | Range for 99 shuffles | Earlier, after offset |
|---|---:|---:|---:|---:|---:|---:|
| Central 4 × 4 vs rest | 689 | 273–338 | 341 | 344 | 176–236 | 234 |
| Top vs bottom | 390 | 227–288 | 259 | 296 | 183–235 | 233 |
| Checkerboard | 192 | 226–277 | 154 | 131 | 175–220 | 118 |

Add the two logit vectors and subtract the blank vector. Compare argmax with direct whole evaluation. The first panel's 689 centre changes include 509 losses and 35 gains. The remaining changes are between wrong answers. A clipped additive version at the last hidden layer changes 690, 392 and 194 decisions respectively. The frozen recurrence gives zero changed decisions in both panels. Maximum absolute hidden response error on the trained primary panel was $1.07\times10^{-14}$ in float64. Float32 argmax agrees. Exact archive replay is a different, bitwise test.

[Location controls](location.py) exchange mask membership among equal-intensity pixels within each image. This fixes the whole and the exact histogram of both parts, including zeros, while varying geometry. Use 42001–42099 in the first panel and 43001–43099 in the [follow-up](confirm.py), retaining dependence across fits and masks. All six directional contrasts are outside their shuffle ranges, one-sided rank 0.01 each. The directions were chosen after the first panel and fixed before the second. These are conditional descriptive ranks, with correlated comparisons. Masks are constructed from the stimuli. No claim of a randomised population study follows. Shuffled-label fits also show the checkerboard contrast (829 vs 846–921), while the centre contrast disappears (878 vs 834–904).

[Offset check](offset.py), added after viewing both panels, estimates the mean whole-minus-additive logit vector per model and split on that model's training images without labels. Apply exactly that fixed correction to all test images. In the earlier panel the difference between centre and horizontal is reduced to one decision. The permutation ranges refer to the uncorrected measurements only. The centre's raw rank does not isolate a unique mechanism. The example in the PDF is the first test case in 81101 with the whole and both other splits correct but the centre split wrong.

### Which layer generated the interaction?

At the last hidden layer use $L=F(q,a)$ and $C=D h-L$. Removing $C$ leaves the response with incoming interaction set to zero. For each removal clip to nonnegative activity, then shrink the longer change on each image to the smaller Euclidean length. This is a partial perturbation. A different allocation uses $C=r$ and $L=D h-r$. The two allocations place the threshold crossing in different terms. We kept all downstream weights fixed.

| Matched changes on new panel | Centre | Horizontal | Checkerboard |
|---|---:|---:|---:|
| Local | 174 | 116 | 42 |
| Carried | 256 | 138 | 64 |
| Local under alternate allocation | 201 | 122 | 67 |
| Carried under alternate allocation | 276 | 148 | 83 |

Carried edits changed more decisions in aggregate in all three splits, with individual reversals and smaller differences on some splits. The earlier panel gave 203 vs 112, 133 vs 120 and 57 vs 45. Counts alone do not identify task-critical units. For example, removing matched local activity on the horizontal split reduced accuracy but improved mean log loss. [Summary](results/summary.json), [individual models](results/trained.json.gz), [negative controls](results/permuted.json.gz), [second panel](results/confirmation.json.gz) and [offsets](results/offsets.json.gz) include decisions, per-class recall, log loss, upper tail and high-loss counts (true-class probability under 1%). The latter is a descriptive diagnostic.

## Full deployment bill

[The codec](storage.py) predicts the 5,312 signs after the first matrix per model using earlier weights and previously decoded signs. Synthetic probes use all 2,016 pixel pairs, starting with unit intensity. The candidates are centred previous weights, joint responses and continuous interactions. Compute a centred Gram matrix after clipping the features to ±8 and rounding in units of 1/4096. Its strict lower triangle enforces causal order. Each outgoing column uses the sign of its dot product against earlier signs. The confidence index is twice the absolute dot product divided by the row norm (at least 1), floored and capped at 7. The [donor bins](results/bins.json) are add-one smoothed and frozen. Zero prediction uses probability 1/2. The learned and direct kernels agree exactly after quantisation.

| Eight networks | Archive | Reader | Total bytes |
|---|---:|---:|---:|
| Pooled direct PFX1 | 268,016 | 1,304 | 269,320 |
| Previous weights | 268,030 | 3,170 | 271,200 |
| Joint responses | 268,019 | 3,170 | 271,189 |
| Continuous, compiled | 268,075 | 3,170 | 271,245 |
| Continuous, retained | 268,082 | 3,170 | 271,252 |

[CI01 reader](../../san/hasa/interaction_reader.py) adds a little-endian preamble (4-byte magic, mode, 16-bit permutation seed, optional length, 8 probability bytes). The retained version adds a bit count and 6 padded bytes. The deployed decoder runs the compiled equivalent. A pooled depth-three PFX1 header follows. Each body has two 16-bit lengths, the prefix archive body with the indicated signs removed, and a binary rANS stream with initial state. The original 5,312 sign **bytes across eight models** became 5,323 bytes. Add 16 + 7 + 32 bytes of framing and 1,866 bytes of new reader source (zlib level 9 plus four-byte length). Total excess is 1,932 bytes. Python, NumPy and the existing SAN runtime are shared. No encoder or research effort is included in the deployment comparison.

On 99 whole-unit correspondence shuffles (41001–41099) pooled across recipients, the trained totals range from 271,275 to 271,286 bytes. The four random-label fits use 137,438 vs 135,514 directly and tie or lose to 48 shuffles. The [ledger](results/storage.json) includes all lengths, seeds and hashes. All main archives and the first and last shuffles were decoded. All parameters and ordinary and one-column left-shifted logits match byte for byte. Only the 12 fresh networks enter this coding experiment.

## Reproduction and remaining questions

Run from the repository root with the previous checkpoints. CPU, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, GCC and ReportLab 4.4.10. No GPU or new dependencies for the SAN runtime.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_continuous_transfer.py'
for stage in induce calibrate train storage intervene location confirm offset; do
    nohup python3 -m "benchmarks.continuous_transfer.$stage" "$out"
done
diff -rq benchmarks/continuous_transfer/results "$out"
nohup python3 -m benchmarks.continuous_transfer.report
nohup python3 -m benchmarks.continuous_transfer.report "$out/How-the-parts-fit.pdf"
```

Two runs on the same software stack matched all 37 data files, including the checkpoints. The scoped neural and graph regression run passed 91 tests. The [primary summary](results/summary.json) SHA-256 is `82ab1b9673618a197da20cb000e65e46bc1f0d430410d658cd039ba6dba099b3`.

**Disproven here.** Sign prediction by the continuous code fails even before adding reader bytes. A high rank against shuffled assignments is insufficient.

**Goal.** Find reuse that survives a strong direct alternative. **Where we stopped.** Even perfect recovery of the interaction did not compress the sign stream. The native coordinate choices and positive part are given. Generalisation beyond the digit dataset, biological data, and other activation families remains open.

**Clues toward a solution.** A fixed ten-number bias recovered 292 net correct answers in the primary centre split. Separate persistent offsets from image-specific residuals before attribution. **Likely unlock.** Evaluate a predictor of those residuals using only part responses and no full graph, with a new stimulus set, a paid calibration set and a direct linear control. Measure lost and gained choices separately and account for the complete cost of establishing the coordinate system.
