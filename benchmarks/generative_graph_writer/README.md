# Learning how to write a predictor's graph

Can an abstractor learn from earlier changes to a predictor which graph edits to try on the next problem? Can it tell when several different programs agree on every observation? These are two separate pilots. The first learns a ranking rule. The second uses exact enumeration to diagnose what the rule would need to ask next. No production SAN behaviour changed.

## An experiment that distinguishes four explanations

The [multidomain code](https://github.com/jutaipal/self-abstracting-networks/blob/019edf7c3ec66e305dc2c0943a692dccd1de7d5e/san/hasa/graph_primitives.py#L23-L79) implements breadth-first search of the seed's connected component and counts distinct neighbouring vertices of each state. On [Go task 5A](https://github.com/jutaipal/self-abstracting-networks/blob/019edf7c3ec66e305dc2c0943a692dccd1de7d5e/experiments/cross_domain_pilot/go_task.py), the number of empty neighbours of that component **is the target**. The [runner](https://github.com/jutaipal/self-abstracting-networks/blob/019edf7c3ec66e305dc2c0943a692dccd1de7d5e/experiments/wave3_messy/run_wave3_and_graph.py#L152-L180) supplies this value for every board from the input alone. This is valid feature engineering. It provides no evidence that SAN learned to iterate. The [recorded fit](https://github.com/jutaipal/self-abstracting-networks/blob/019edf7c3ec66e305dc2c0943a692dccd1de7d5e/results/wave3_messy/wave3_and_graph_results.json) is 0.2500 times seed degree times that count. Every centre seed has degree four. Ridge also gets 0.00005 reported long-chain RMSE.

I checked the primitive against the original label generator on all 4,500 boards. It agreed exactly. I also reconstructed the reported formula from its displayed coefficient, without rerunning or recovering the fitted SAN object.

[walk_probe.py](walk_probe.py) starts from the grid adjacency, seed and colours. It compiles 120 candidate descriptions from three traversal masks, four depths (0, 1, 2 or fixed point), five reductions and two scalings. This hand-designed space includes the published shortcut. It contains duplicate functions. A step adds all neighbours satisfying the chosen mask to the current set. A fixed point needs at most 24 additions on this grid. The final reduction can count the unique empty vertices outside the set adjacent to it.

On any group of at most three stones every stone is within two steps of the seed. This proves that more examples of the same kind cannot distinguish depth two from closure. Similarly, centre seeds cannot identify spurious degree scaling. Training on 1,800 boards left four exact descriptions, which remained exact on 900 validation and 900 short-chain test boards.

| Candidate | Wrong on 900 long-chain centre boards | Four stones from a corner |
|---|---:|---:|
| Two steps | 420 | 3 |
| Two steps times degree / 4 | 420 | 1.5 |
| Fixed point | 0 | **5** |
| Fixed point times degree / 4 | 0 | 2.5 |

Long chains had 4–18 stones. The capped walk missed by at least two liberties 115 times, with overall RMSE 0.991071. These are independent probe results for candidate programs. They do not attribute the 420 errors to the published SAN fit.

For a finite set of surviving programs H, select the unlabelled query x minimizing the largest surviving class max_y |{h in H with h(x) = y}|. Break ties by fewer stones and then row and column. This is a worst-case criterion for noiseless answers with equal query costs. Over 30 horizontal segments in the first and middle rows, rooted at their left end, the probe chose four contiguous stones from the upper left corner. Four distinct predictions give the optimum possible worst case of one survivor. The original oracle returned five (four below and one to the right). A hypothetical capped target would instead return three. An exact integer output constraint could also reject fractional predictions without a label. The query extends the original centre-only task. If that extension is out of scope, scaling remains unidentifiable there.

This is an exploratory test. I designed the program set and the query pool after seeing the published rule and manually identifying the corner example. The selector uses no labels of candidate boards or test rows. Its success verifies this discrimination mechanism in a constructed case. It has yet to generate its own candidate families or query pool. [Probe results](go_probe.json) and [raw boards](go_rows.csv.gz) include the zero-error alternatives. Rows encode white, empty and black as W, dot and B. The replay checks disjointness up to rotations and reflections.

## Learning which change to try

The [earlier generator](../particular_graph_writer/) gives the forward map. Let s be the sum of the input activities. Consider adding a joint state t = w x_i x_j in either context or both. It changes the expected count to (s + 2t)/(1 + s + t). In an alternative measurement the empty-state probability is 1/(1 + s + t). A rival explanation changes only the readout by a context-specific signed offset. The singleton coefficients are already calibrated and frozen to isolate structural choice.

[learn.py](learn.py) uses 200 independent three-input problems (seeds 43000–43199) and 80 development problems (44000–44079). Each supplies 11 edits. Fit each edit on the same 48 noisy observations using a grid of 17 coefficients and measure its gain in Gaussian log likelihood in bits on 24 other observations. Centre gains across edits and scale by the larger of four bits and the largest absolute uncentred gain. The [intervention history](history.csv) records these raw gains. Source worlds cycle through shared pair, local pair, readout offset, no pair and weak pair.

The Gaussian Layer Cake solver in [autoseed_graph](https://github.com/jutaipal/autoseed_graph/blob/7db2bc2d343d1e9cc6278d79dd4c2a565ad669ec/autoseed_graph/layer_cake.py) learns a score from 20 supplied training descriptors. The planted answer and input names are withheld. For residual r in noise units let z be its inner product with the unit tangent of an edit, and b the corresponding alignment with the finite change at unit coefficient. Use the positive part for positive-only edits and absolute value for signed offsets. The [frozen rule](rules.json) ranks by

    0.2551 b²/||r||² + 0.2607 z²/||r||² + 0.1487 b/||r|| + 0.00814 z.

For a linear edit with free positive amplitude, maximizing the squared-error reduction gives z² by completing the square. Thus the hand comparator is strong by construction. No superiority over this baseline emerged.

[evaluate.py](evaluate.py) ranks before any per-edit refits. Fit the top one or three and keep the best only if validation gain exceeds four bits. This threshold is a heuristic. The offline replay computes every outcome for paired comparisons. Computing the descriptors also costs work for every candidate. No speedup or formal error control is claimed.

| Unseen suite, 384 problems each | No edit | Random 1 | Shuffled 1 | Tangent 1 | Learned 1 | Learned 3 | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three inputs, expected count | 0.130681 | 0.112980 | 0.104196 | 0.042767 | 0.042847 | 0.042985 | 0.043445 |
| Five inputs, expected count | 0.107844 | 0.099100 | 0.087810 | 0.035130 | 0.035130 | 0.035358 | 0.035774 |
| Five inputs, empty probability | 0.022735 | 0.021572 | 0.011461 | 0.009175 | 0.009190 | 0.008908 | 0.008970 |

Entries are mean per-problem RMSE against 256 noiseless observations over a wider input range. Each suite contains 64 instances of each of six worlds. The sixth has no co-occurrence in train or validation. The shuffled control permutes entire source gain vectors (seed 556), preserving within-task dependence and retaining the real development split. It is a diagnostic. Candidate rows are dependent and no row-wise significance is inferred.

On five-input expected counts, learning and the tangent rule made identical final decisions on all 384 tasks. With one refit out of 32 choices the learned rule recovered 64/64 shared, 60/64 local and 64/64 offset edits, and correctly retained the base in all 64 no-pair tasks. The fraction of errors exceeding 0.15 fell from 13.38% to 3.11%. It proposed the true weak edit 12/64 times but accepted it 0/64 times. With no co-occurrence every pair has exactly zero effect on accessible rows, so the graph cannot be identified from these data. The exhaustive search also selects using finite validation data, so its test score need not dominate. See [summary](summary.csv) and [paired records](transfer.csv.gz). An index of -1 denotes the unchanged graph.

## Open question

**Goal.** Learn a reusable graph-writing rule from repeated successful edits, including how to compose, stop and ask for further evidence.

**Where I stopped.** Both libraries are supplied. The learned scorer has no advantage over alignment here. The Go query selector is separate and exact. PWM500 and real-world transfer remain pending.

**Clues.** A poor rank, a rejected weak effect and indistinguishable programs require different remedies. An input graph is the object of a walk. The predictor graph is where a writer inserts a repeatable operator.

**Likely unlock.** Compress repeated local edits into a proposed loop with a shared update. Preserve the bounded alternative. Give the director the predicted consequences of both programs on inexpensive interventions. Measure validation benefit and experimental cost separately. For noisy responses use predictive distributions and expected reduction in decision loss.

**Smallest discriminating experiment.** Hide the finished boundary-count feature and the complete loop. Supply only neighbour expansion, state tests, union and reductions. Learn on problem families mixing fixed-radius and closure targets. Freeze before new graph sizes, irregular topologies and seed locations. Compare at equal search and query budgets against fixed depth, always using closure, exhaustive grammar search and random queries. Score correct program behaviour on counterexamples. Require the learner to invent or reuse iteration before crediting autonomous abstraction.

## Reproduction

Run from this directory with local Git objects for both pinned revisions. The script extracts the dependencies into a fresh temporary directory. It isolates the original 5A builder and omits 5B rollouts. The offline option accepts `--prepared` followed by a directory containing the three pinned Python dependencies.

```sh
nohup bash replay.sh /path/to/autoseed_graph /path/to/self-abstracting-networks > replay.log 2>&1 &
```

Codex (GPT-6), 2026-12-31, `generative-graph-writer`. CPU, x86-64 Xeon Platinum 8370C, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. All six uncompressed outputs matched [checksums](checksums) on replay with staged dependencies. Other numerical libraries may change last digits. See [mission](MISSION.md) and [scoreboard](LEADERBOARD.tsv).
