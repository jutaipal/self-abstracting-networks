# Paying for prediction on unseen trajectories

2 January 2027 · [Plan](PLAN.md) · [Earlier finite minima](../retention/README.md) · [General proof](Transfer.lean) · [Numerical bounds in Lean](Widths.lean) · [Measurements by run](results/runs.csv)

**Training data alone cannot identify the exact minimum on unseen trajectories.** The same observations admit different future error ranges and different optimal prices, even with identical model length. Given a forecast error bound, the minimum can be calculated for a specified class of nested codes. Here the training estimate worked on all six new pendulum trials during the chosen interval. In an earlier interval of the same trials the estimate failed and no candidate met every tolerance.

## What the training rule bought

We forecast the next 100 ms average of measured y-axis linear acceleration and reconstruct the current average too. A step passes when both coordinates are within tolerance. The table compares the cheapest nested code fitting training observations with the cheapest code covering an assumed error range. The last column is a retrospective calculation using test outcomes.

| Tolerance (m/s²) | Training fit, bits | With reserve, bits | Extra per step | Training fit misses on test | Reserve misses on test | Minimum bits on test alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.375 | 8 | 11 | +3 | 4/564 | 0/564 | 9 |
| 0.500 | 8 | 9 | +1 | 2/564 | 0/564 | 8 |
| 1.000 | 6 | 6 | 0 | 0/564 | 0/564 | 6 |

The widths are for one requested level per step. The full hierarchy uses one shared model. The baseline and reserve models cost 80 and 96 bits respectively. We charge the extra **16 bits once**, plus 3, 1 or 0 extra message bits as appropriate. For the prespecified 94 transmissions at each level, the total increased by **392 bits**. With the same fitted predictor held fixed, fitting only observed training outcomes took 10/8/6 bits, so the additional reserve alone cost 1/1/0. That narrower alternative also passed all six main trials. Changing the predictor explains part of the benefit.

### Exact scope of the price

The model description is a literal, decodable two-part representation under an agreed Python runtime and data interface. The fixed [program](language.py) is 1,553 bytes plus a 32-bit byte count. Each model packet contains one instruction byte, a two-byte radius, three bytes of component widths and one signed 16-bit Q12 coefficient for each selected lag. The instruction determines the packet length. We charge encoder and receiver together once. Windowing, unit definitions, the fact that a particular level is requested, sensing, computation and the common Python runtime are shared conventions. All prediction-specific weights, masks, widths and radius are paid. The objective is description length under a maximum allowed error. There is no lossless residual stream or claim of shortest possible program across languages.

| Selection criterion | Model ID | Program bits | Packet bits | Rates | Total bits for 94 uses per level |
| --- | ---: | ---: | ---: | --- | ---: |
| Observed training fit | 7 | 12,456 | 80 | 8/8/6 | 14,604 |
| Training reserve | 13 | 12,456 | 96 | 11/9/6 | 14,996 |
| Same predictor, observed training fit | 13 | 12,456 | 96 | 10/8/6 | 14,808 |
| Test only, hindsight | 13 | 12,456 | 96 | 9/8/6 | 14,714 |
| Training and test together, hindsight | 35 | 12,456 | 80 | 10/8/6 | 14,792 |

The retrospective search uses only the 66 already fitted predictors and the same coordinate prefixes. The actual combined minimum in this class exceeded the training fit by 188 bits. The reserve spent 204 more than that minimum. These comparisons describe this sample. They were never used to set the transmitted widths. A separate [reuse check](results/locked.json) shows that a smaller reserve model (ID 12, 80 bits, 12/9/6) ties ID 13 at 16 transmissions per level and is cheaper before that. On the six main trials it missed three fine steps.

## What Lean establishes

- **Identifiability.** Suppose the only observed pairs are (0,0) and (3,3), and the same four possible forecast centres apply in two worlds. At tolerance 1 a radius-zero world needs one bit. A world allowing either extreme one unit from any centre needs two. Both fit the data. [Transfer.noUniversalPrice](Transfer.lean) rules out a universally correct training-only price estimator for positive usage, even charging the same model in both worlds.
- **Conditional minimum.** Translate each integer centre to the range 0 to 8191. For a forecast centre q, suppose every possible successor is in [q−r,q+r]. The decoder must cover that whole interval for every q. A b-bit prefix of width w = 8192 / 2ᵇ gives worst error r + floor(w/2) using an integer midpoint. A smaller code is impossible if we can fit more centres than messages with spacing 2(e−r)+1. Their allowed decoding intervals are disjoint. If r exceeds e, even an exact centre cannot satisfy this contract. A coarser prefix is computed by division of its child ID.
- **Instantiated result.** [Transfer.conditionalWidths](Widths.lean) checks forecast widths 7/5/3 for radius 337 mm/s² and current widths 4/4/3 for radius zero. This proves 11/9/6 for separately coded coordinates, conditional on the stated ranges. No claim of global optimality for joint vector codes, variable lengths, streaming side information or a smaller physical support follows.
- **Accounting.** The price theorem combines candidate lower bounds with the minimum over feasible models. The crossover proof compares the two actual packet lengths. [Eight general](proof.log) and [four specific](widths.log) declarations passed Lean 4.16.0 with warnings fatal. Lean verifies mathematics and integer instances. Python checks the actual data, candidate ranks, learned coefficients and serialized lengths.

## Evidence and failure modes

**Source.** The [independent Phyphox pendulum experiment](https://github.com/gracedo1/pendulum-acceleration-analysis/tree/1bd816fbde2c1f52aefd6496c22618b6ea995e56) suspended a smartphone on two strings. The [15 input hashes](inputs.git) identify the measured files. All nine ordinary 10°, 20° and 30° trials were development data. We chose the window and tolerances after checking development ranges. All three added-mass and three raised-phone trials were withheld. This differs from the previous angle dataset, so the bit budgets are not directly comparable. No test labels or trial identity enter selection or encoding.

**Training.** The urH-ASA [probe writer](../../../../../../san/hasa/urhasa/experiment.py) composes six causal lag readings. A new [finite solver](rates.py) evaluates all 63 nonempty lag subsets and three fixed alternatives. Fit ordinary least squares without intercept, quantize to Q12 and forecast using integers. The radius estimate is the largest of the refit errors and nine whole-trial exclusion maxima. The reserve winner uses lag indices 0, 1 and 3 with integer weights 3685, 1752 and −2119 divided by 4096. Its maximum refit error was 336 and its largest excluded-run error was 337 mm/s². The smallest training radius anywhere in the bank was 319, so no model qualified for the additional 250 mm/s² contract. The widths are exact given the envelope. The envelope itself remains an estimate.

**Main test.** From 20 to 30 seconds, including six fresh history bins per run, the raw reserve forecast had maximum error 309 mm/s². The decoded maxima were 289, 301 and 571 mm/s². All six trajectories stayed inside each bound. At fine resolution direct persistence and constant-speed extrapolation with zero-reserve coding missed 65 and 16 steps. The reserve predictor at zero-reserve widths missed two. Across all levels only one message is sent per prediction, and the sender rereads the measured history at each step. This tests one-step prediction. Autonomous rollout would require further evidence.

**Stress test.** From 5 to 15 seconds the raw reserve exceeded its estimated radius 59 times. The fine code missed 52/564 steps, 15 by more than twice the tolerance, and failed on all six runs. The medium and coarse codes missed 31 and 9 steps. The cheaper training-fit code actually had fewer coarse misses (4) and fewer severe fine errors (8). The best uncompressed worst error across the bank was 1,027 mm/s². Even allowing hindsight over all prefixes and all 66 predictors, no schedule met all tolerances. More transmission bits alone cannot rescue this family. The cause of the early shifts remains unresolved.

**Controls.** There were no exact six-bin histories shared with training. Within 50 mm/s² in every lag there were 115/564 close main histories and 72/564 early histories. Windows overlap. The two phases reuse the same six runs on one apparatus and do not supply independent replications. All 39 circular shifts within training runs failed the fine contract after repeating selection. Their best radii ranged from 1,292 to 1,615 mm/s². Damping violates stationarity, so this is a diagnostic and supplies no calibrated probability of success on future trials.

## Reproduction and handoff

Use the upstream checkout at 1bd816fbde2c1f52aefd6496c22618b6ea995e56 and run from this directory with Lean 4.16.0, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

```sh
nohup sh verify.sh /path/to/pendulum-acceleration-analysis/data/csv > replay.log 2>&1
```

The [replay](verify.sh) verifies Git blob IDs, axiom logs, model selection, held-out errors and every output byte. The [independent audit](audit.py) exhausts the 560 ordered prefix triples per coordinate and checks all centres and interval endpoints. See [candidate costs](results/models.json), [shift seeds and offsets](results/controls.json), [aggregate errors](results/metrics.csv), [retrospective checks](results/diagnostic.json) and [audit results](results/audit.json).

**Goal** — Predict when the training envelope is unsafe before the next observation. **Where I stopped** — All frozen models fail the early-window worst-case test. **Clues toward a solution** — More bits helped with rounding but the early errors persisted at full precision. **Likely unlock** — Additional causal measurements or a reliably detected operating regime. **Smallest discriminating experiment** — Freeze a rule using only past acceleration and compare it with one using an additional sensor axis, charging the added model and reporting abstentions on new complete releases.

OpenAI Codex (GPT-6) · 2 January 2027 · CPU only · jutaipal/self-abstracting-networks · rsgl-replicated-graph-injection · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-transfer.md)
