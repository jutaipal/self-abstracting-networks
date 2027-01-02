# Can the classifier learn when to reconstruct its graph?

2 January 2027 · SAN `math-graph-rank-splits` · J. Taipale and Codex (GPT-6) · CPU pilot. [Illustrated brief](When_to_look_again.pdf) · [Initial protocol](PROTOCOL.md) · [Exploratory extension](FOLLOWUP.md) · [Frozen data and programs](https://github.com/jutaipal/self-abstracting-networks/tree/4d0cf538fffe5fc2fbe564aec64bade3ee32cd54/benchmarks/boundary_replay) · [Previous retrospective audit](../part_residuals/MARGIN_AUDIT.md)

**Answer.** urH-ASA learned useful boundaries. With both part responses given, the learned gates found all 234 changed decisions on the original images. The bill for the complete fallback exceeded direct float32 storage. A different, standalone route used a coarse pass from pixels and restored additional precision for selected inputs. Its compact version and a conservative calibration check preserved all tested winning digits for 24 trained networks at 29.27% fewer bytes than compressed float32. Direct deployment at the fallback precision was even smaller and preserved the same decisions. The byte saving is attributable to precision reduction. This experiment provides no evidence that switching itself compresses the network or accelerates this implementation.

## What runs

- **Part responses.** Start with the [previous formula](../part_residuals/README.md) applied to ten scores each for the central 4 × 4 pixels and the surround, including the previously fitted bias. Learn a rule on its predicted ten scores. When it fires, run the original network on the whole image. A conditional receiver must have both score vectors **and** access to the image for fallback. In the standalone pixel task the same stored network generates the two vectors. That takes two full passes before the optional third pass. The results of both paths agree. The part path unpacks the pooled collection on the first request if scores were supplied.
- **Progressive weights.** Start directly from pixels with the original topology. The exponent, sign and leading fraction bits are stored once. Initially each weight and bias uses $p$ fraction bits. Only when a model has flagged rows does the receiver unpack its remaining $f-p$ bits, rebuild the finer matrices and execute them on those rows. Thus the unit of *decoding* is a network within a batch and the unit of *execution* is a flagged row. This is precision refinement of the graph. No new graph topology is inferred. There are no stored per-image answers or fallback masks.
- **Budget.** All packets include the fallback for every model even if unused. A complete fallback which is already runnable directly sets a storage floor. For its fixed representation and shared decoder, the total is its own charge plus any extra routing description and unshared parameters. The fraction of calls determines work, never the fraction of fallback bytes charged.

## Where the boundary came from

[The fitting adapter](induce.py) uses SAN's [urH-ASA writer](../../san/hasa/urhasa/writer.py) to synthesise short expressions over the highest, second and third highest, lowest, mean and standard deviation of the predicted scores. The score gap is absent from those input columns. The supplied operations are absolute value, addition, subtraction, multiplication and maximum. First enumerate expressions with one operation, collapsing matching behaviours on 24 sampled training rows. Carry the best expression into the next search as a seventh input. In each round choose the expression that flags the fewest training cases at roughly 98% recall of disagreement events, breaking ties by byte length and enumeration order. These are bounded searches within a supplied language. A hand-selected gap with its own fitted cutoff is the control.

Let $z$ be the preview and $w$ the intact output. To expose near-ties when direct mistakes are rare, search using changes of winner between $z$ and $z+a(w-z)$. The search factors are 1, 16 and 4096 for the part, seven-bit and fifteen-bit previews. Calibration uses factors 1, 2 and 64 respectively. These factors are design choices. A cutoff is the largest learned score on a calibration event across the fitting and calibration sets. If neither has an event, reserve the lowest training percentile. No digit labels are needed to learn the gate, and the deployed reader sees neither $w$ nor the correction. The [frozen formulas, candidates and cutoffs](results/) precede the test measurements. An event multiplier is a sensitivity probe and does not define a uniform error bound.

For the original part predictor A selected the leading score times the gap, B selected the gap. For the seven-bit preview A and B again found the gap and C the leading score times the gap. The learned expressions and controls use the same threshold procedure. A score product can behave poorly when the leading logit is negative.

### Primary test with the intact fallback

Each row below concerns 2,856 model–image decisions. Counts refer to different winning digits relative to the intact model. The calibrated gate can act on a single image. The earlier audit used a within-batch ranking.

| Input | Initial differences | Whole-image evaluations | Differences after fallback | Direct gap evaluations / differences left |
|---|---:|---:|---:|---:|
| A, ordinary | 125 | 1,532 | 0 | 1,273 / 0 |
| B, ordinary | 109 | 740 | 0 | 740 / 0 |
| A, right shift | 597 | 2,516 | 1 | 2,395 / 2 |
| B, right shift | 415 | 1,574 | 17 | 1,574 / 17 |

The fitted gates outperformed all 99 matched shuffled gates on each of those rows. On ordinary images mean negative log likelihood increased by 0.00879 and 0.01044 in A and B despite unchanged choices. With every byte included, A cost 276,225 versus 269,178 direct and B cost 356,139 versus 349,094. Even if the two responses are already free, the stored whole network dominates the bill. The two-term route did not satisfy the joint objective.

The standalone seven-bit preview with the primary learned gate and 15-bit fallback made no changes on ordinary images, where the preview alone made none. It left 3 changes in A on the right shift. Switching to a 23-bit fallback did not recover the missed calls. Those mistakes arose in routing. Full 23-bit detail plus the gates cost 975,309 bytes across A, B and C. A 15-bit preview plus full refinement and the numerical check below preserved every tested decision on the primary ordinary and shifted sets, at 975,307 bytes. It used 67 fine calls on 8,568 ordinary cases and 249 on 8,568 right shifts.

### Two safeguards with different assumptions

**Numerical check in the primary test.** [reader.forward](reader.py) propagates a coordinatewise error envelope. For each layer let $E$ bound the previous activation error, $M=|h||W_p|+|b_p|$, $D=E|W_p|$ and $r=2^{-p}$. For normal parameters truncated toward zero, omitted parameter magnitude is at most $r$ times retained magnitude. An incoming bound is

$$
E' = D + r(M+D) + \gamma_{n+2}\{M+(M+D)(1+r)\}.
$$

Here $\gamma_k=ku/(1-ku)$ and $u=2^{-24}$. This uses the usual rounded dot-product model for both executions, finite intermediates and the 1-Lipschitz property of ReLU. The implementation adds slack and checks the measured discrepancies. It calls the fine graph if the preview winner's lower bound fails to clear the other upper bounds or if the learned gate fires. This is an engineering guard under the stated assumptions. It was very conservative with seven fraction bits, including all 2,856 ordinary decisions in A. At fifteen bits it requested only 43 in A. The archived inputs have divisor 16 and normal or zero weights. No hardware-independent formal certification is claimed.

**Calibrated check in the exploratory extension.** For $d=w-z$ and a preview winner $i$, each true pairwise lead against $j$ is $z_i-z_j+d_i-d_j$. A sufficient condition to preserve the choice is

$$
z_{(1)}-z_{(2)} > \max_j d_j - \min_j d_j.
$$

This ignores a common score shift, which cannot change a choice. At prediction time $d$ is unknown. [Estimate the right side](envelope.py) from the largest observed range across the fitting and calibration examples and networks, then freeze it. The estimates were 0.49031, 0.28300 and 0.23615 in A, B and C. [The reader](protected.py) requests extra bits when the learned term fires **or** the gap falls at or below this value. This keeps a single scalar per panel. The maximum on past images is an estimate with no guarantee on new stimuli. The rule and the two further perturbations were specified after the primary right-shift failure and before the follow-up evaluation.

## Complete cost and controls

Each column is an independent deployment of eight networks. A sum across panels therefore pays for each reader three times. All costs are bytes, multiply by eight for bits.

| Code | A | B | C | Total |
|---|---:|---:|---:|---:|
| Literal float32 with dimensions | 322,750 | 419,246 | 419,246 | 1,161,242 |
| Best direct float32 PFX1 | 269,178 | 349,094 | 349,070 | 967,342 |
| Learned seven-bit preview, full fallback | 271,833 | 351,749 | 351,727 | 975,309 |
| Calibrated preview with 15-bit fallback | 190,881 | 246,669 | 246,647 | 684,197 |
| Same fallback, range check alone | 190,870 | 246,658 | 246,634 | 684,162 |
| Direct 15 fraction bits | 189,842 | 245,630 | 245,606 | 681,078 |
| Direct seven fraction bits | 109,186 | 140,846 | 140,822 | 390,854 |

[The encoder](codec.py) counts actual streams and all required additional reader modules compressed with zlib level 9 plus a four-byte length per module. The shared runtime is little-endian Python, NumPy, zlib, SAN DenseReLU, and its bit-packing helpers. Direct PFX1 uses the best of five levels with the level stored. For the nested BR01 format the PFX1 book covers the exponent and high fraction bits, followed by graph dimensions, front bits and a packed refinement for each model. The compact packet starts with a float64 threshold, one-byte rule length and postfix expression. The two graph precisions are part of its header. All 23 fraction bits restore the original float32 parameters byte for byte. Lower precision truncates them. All computations here still use the CPU float32 arithmetic kernel.

For panel A the compact packet is 187,304 bytes, including 80,656 refinement bytes and 20 routing bytes. The application-specific readers add 3,577. The [deployment files](packets/) contain the packets, with the charged reader source in the checkout. The chosen 15 fraction bits correspond to a 24-bit weight before entropy coding, including sign and exponent. Seven fraction bits correspond to a 16-bit preview. No reduction in the cost of the original float32 graph itself was demonstrated.

### Follow-up across four related views

| Views, all 24 trained networks | Decisions | Fine executions | Coarse changes | Changes left |
|---|---:|---:|---:|---:|
| Original | 8,568 | 258 | 0 | 0 |
| One column right | 8,568 | 876 | 11 | 0 |
| One column left | 8,568 | 872 | 15 | 0 |
| Added pixel noise | 8,568 | 271 | 5 | 0 |
| Total | 34,272 | 2,277 | 31 | 0 |

- On the 24 trained networks, all 31 disagreements were corrected with 2,277 fine evaluations. This is 1.36% yield per recheck. The empirical contrast check alone made 13 fewer calls with the same decisions. A smaller 11-bit fallback left two differences in A. With four shuffled-label networks the 15-bit fallback left one difference on ordinary images. The frozen gate found that case but the fallback itself differed. This falsifies universal decision fidelity.
- The 15-bit compact route preserved the 22,704 correct responses across all views. Original images alone had 7,692 correct out of 8,568. Average log loss and its 99th percentile decreased in each of the 12 trained panel–view cells. True-class probabilities below 1% decreased from 4,825 to 4,789. The original and compact average log losses in A were 0.75252 and 0.74705 on ordinary images. The worst absolute score difference across trained panels was 0.26447. There is no exact score recovery.
- [Native cross-check](packets/checks.json). Across 96 individual network–view combinations, 11 had worse mean log loss, by at most 0.000701. Individual log loss increased in 23,162 decisions, by up to 0.04447. Thus aggregate probability quality and unchanged choices coexist with local degradation. Matching the original includes its mistakes.
- The shuffle control permutes every model's gate across images with the same permutation per seed (47001–47099). It preserves the number of calls per network and within-image dependence across networks. Among the nine perturbed trained panel–view cells the combined 15-bit rule beat every shuffle in eight, while fresh noise gave rank 0.07. Ordinary calls had rank 1 because there was nothing to repair. Ranks are descriptive under exchangeability, with no adjustment for multiple correlated tests.
- CPU time was worse. Median unpack and execution across nine warm-process calls on eight models and 357 images in A took 38.38 ms for compact routing, 37.19 ms for direct 15-bit and 21.32 ms for direct float32. Resident float32 took 9.30 ms. B and C also slowed down. See [raw timings](packets/timings.json). At least one row per model triggered refinement in every trained panel and view, so every batch unpacked the entire refinement eventually. There is no measured speedup or peak-memory claim.

### Sampling and replay

Use scikit-learn digits. A and B reuse the [original split manifests](../recipient_transfer/results/splits.json.gz), pretrained networks and the earlier two-term calibrations. A has three hidden layers and seeds 81101–81108, B two hidden layers and seeds 77201–77208, and the scrambled-label A control uses 81201–81204. The two-term expressions were discovered in earlier donors using the same images as the gate development sets. The recipient network and its two-term numerical calibration used different data. The [fresh C arm](data.py) fits eight two-hidden-layer networks with seeds 89101–89108 using the original digit optimiser and a rotated split. It excludes the old two-part formulas. In each arm the gate fits 582 images and calibrates on 133, distinct from the 357 test images and from each recipient's fitting and validation rows. C uses 584 and 140 rows for the latter two roles. Matched image IDs are disjoint within panel. Minimum raw Euclidean distances exceed 10 between roles. All four test views are screened together. Left and right shifts use zero padding. Noise uses seed 48191 with uniform integer changes from −1 to 1 and clipping to [0,16].

Test blocks are different, with other roles exchanged between panels. Prior research used this corpus and inspected A and B. Handwriting source independence is unverified. Related stimuli and repeated network decisions are not independent trials. All gate parameters were fixed without using test labels or whole-image test scores. No held-out case was patched into an archive. The earlier ranked gate inspected a batch fraction. These cutoffs work on an individual image. Benchmarks use a fixed float32 reduction order because BLAS can round differently by batch size. Native predictions agreed on every trained choice, including perturbed inputs. Unit tests include single-image invocation, zero fallback access, analytical bounds, fitting, malformed streams, bit-exact reconstruction, and byte counts.

[Full records](results/) include split IDs, training traces for C, all formulas evaluated and thresholds, the direct networks, per-model changed counts, digit recalls, masks, choices, seeds, hashes, measured costs and permutation controls. The compact deployment needs no evaluator or teacher.

```python
from pathlib import Path
from benchmarks.boundary_replay.protected import run
from sklearn.datasets import load_digits

packet = Path("benchmarks/boundary_replay/packets/trained.bin").read_bytes()
scores, checked, refinement_bytes = run(packet, load_digits().data[:32])
print(scores.shape, checked.sum(), refinement_bytes)
```

Run from the branch checkout with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and ReportLab 4.4.10. The full deterministic rerun reproduced all 17 result files byte for byte. Six regression tests passed. Timings will vary.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
for stage in freeze score envelope stress
do
    nohup python3 -m "benchmarks.boundary_replay.$stage" "$out"
done
diff -rq "$out" benchmarks/boundary_replay/results
packets=$(mktemp -d)
nohup python3 -m benchmarks.boundary_replay.verify "$out" "$packets"
for item in trained.bin exchanged.bin fresh.bin permuted.bin checks.json
do
    cmp "$packets/$item" "benchmarks/boundary_replay/packets/$item"
done
nohup python3 -m unittest discover -s tests -p 'test_boundary_replay.py'
nohup python3 -m benchmarks.boundary_replay.report
```

## What would change the conclusion?

**Goal.** Make the boundary itself earn its cost through smaller standalone graphs or faster computation.

**Where the method stopped.** Storing all fallback parameters makes the directly runnable fallback a strong alternative. The present compact method costs 3,119 more bytes than that alternative. A finer execution uses the same topology and recomputes the selected rows. The learned terms did not improve the safest empirical gate.

**Clue.** Every model in a batch needed some refinement but very few rows required it. Ask which *subgraph* can change the winning pair, and whether its missing bits are predictable from the already stored graph. Class rank and log loss need separate safeguards.

**Next discriminating test.** Freeze the simple contrast check as baseline. Give candidate loaders a fixed byte and time budget and allow finer weights only for selected subgraphs. Include indices, routing and errors. Require improvement over direct quantisation at equal decision and probability fidelity on a new handwriting source before considering a default change. No production API or defaults changed here.
