# Write the graph before fitting its parameters

Can a finite description of the allowed states generate a predictor that works immediately and can later be revised? This synthetic pilot separates three decisions. Calibrate an existing mechanism, change which states are possible, or revise how the instrument sees the state. It uses dimensionless inputs and outputs throughout.

## A small executable example

The task is to predict the mean number of occupants in a system with three input activities and capacity two. A graph generator takes a list of allowed pairs and their contexts. Each state becomes a product node with two outgoing connections. It contributes its weight to the partition sum and its count times its weight to the numerator. Dividing gives a parameterised predictor before fitting. The compiler in [pilot.py](pilot.py) builds this calculation as matrices. No hidden neural layers are required.

For activities a, b, c let s = a + b + c. With the empty state and three singleton states the prediction is s / (1 + s). Authorising the pair AB adds t = w a b in the applicable contexts. The resulting graph predicts (s + 2t) / (1 + s + t). With a = b = 1, c = 0 and unit weight, the edit changes 2/3 to 1. On every single-input observation the graphs agree. No adjustment of positive singleton scales can make the first graph exceed one.

From this directory, the following example returns 1 and 2/3 without training.

```python
import numpy as np
from pilot import Graph
g = Graph([(0, 1, 0)])  # pair A,B is allowed only in context 0
run = g.write(np.array([[1.,1.,0.],[1.,1.,0.]]), np.array([0,1]))
print(run(np.array([0.,0.,0.,1.])))
```

The first three numbers are log-scale corrections with Gaussian shrinkage to zero (SD 0.25). A permitted pair adds a nonnegative weight with shrinkage to zero (scale 1). Setting the pair weight to zero reproduces the previous function. Removing the pair or tying its weights over contexts changes the graph description. As the dense graph can express sparse graphs, any advantage over dense fitting here concerns estimation and selection.

## Pilot and failure

[Raw rows](results.csv) cover seeds 3100–3131. Each trial uses 48 fitting examples, 24 selection examples and 512 independent test inputs. The two contexts are balanced. Input log activities are uniform on [−2,1] during development and [−2,2] on test. The wider test includes familiar as well as new values. Score is mean across seeds of each trial's RMSE against the noise-free conditional mean. Training and selection labels have Gaussian noise SD 0.05. The writer sees data and a fixed menu of graphs. It receives neither the planted pair nor its scope.

| World | Leashes only | Shared edits only | Shared or local edit | Fit all pairs separately per context |
|---|---:|---:|---:|---:|
| Shared pair | .23861 | .01332 | .01332 | .03204 |
| Local pair | .18449 | .16154 | .01341 | .02844 |
| No pair | .00895 | .00895 | .00895 | .03533 |
| No joint inputs during development | .20042 | .20042 | .20042 | .20032 |
| Unmodelled readout shift | .06662 | .06648 | .07495 | .08221 |

The scoped search compares the base with nine proposals (three pairs × three scopes), each jointly refitted on training rows. A four-bit preference for the base is added to held-out Gaussian loss in bits for every edit. This is a heuristic. Search spends more fits than a single dense or local fit. All arms receive the same observations, and the pilot does not establish compute efficiency or false-positive control. The correct physics is among the candidates by construction in the strong-pair worlds. There is no generic neural baseline here.

An initial numerical failure is preserved in [solver_stall.csv](solver_stall.csv). To reproduce that historical version, set the optimiser start in Graph.fit to np.zeros(len(sd)) and omit the solver-stall regression assertion in verify. Starting exactly at the bound caused small trust-region steps and premature termination. Use an interior starting value of 0.1 when fitting. Keep zero available for checking function preservation. Tests also check the analytic Jacobian and repeatability.

## Let alternative explanations compete

The original selector invented pairs in 30/32 trials with a measurement offset. After seeing this, I added two alternatives, one signed readout offset per possible context, leaving the state graph alone. [contest.py](contest.py) reruns both menus on fresh paired seeds 9100–9131. No selection uses test labels. [Raw rows](contest.csv) contain validation scores in base, AB, AC, BC, readout order. Each pair has suborder shared, context 0, context 1. Readout options follow context order 0, 1.

| World | Pair selections before / after adding readout options | Exact extended choice | RMSE before / after |
|---|---:|---:|---:|
| Shared pair | 32 / 32 | 32/32 | .01214 / .01214 |
| Local pair | 32 / 32 | 32/32 | .01173 / .01173 |
| No pair | 0 / 0 | 32/32 | .00759 / .00759 |
| No joint inputs during development | 0 / 0 | 0/32 | .20052 / .20052 |
| Readout offset | 32 / 2 | 28/32 | .07347 / .01624 |
| Weak local pair | 2 / 2 | 2/32 | .03202 / .03202 |

In the offset world two further trials selected the wrong offset context. The planted offset is an explicit candidate in the expanded menu. In the weak world the true pair weight is 0.08 versus 0.85 for strong pairs. Post hoc, the correct pair and scope ranked first among the nine pair candidates on 18/32 seeds and among the top three on 21/32. This is an exploration diagnostic. Only 2/32 survived selection. In contrast, for isolated inputs all pair products are zero, so no rank can identify the pair from those observations.

## Implications for SAN

Use Layer Cake to screen complete edits cheaply, preserve weak candidates for exploration, and let Red Plenty compare local and shared versions of each mechanism. Ask a critic to find alternative explanations at the input, physical and readout layers. Verify complete graph swaps after refitting all affected parameters. This pilot enumerates a tiny menu directly. It does not call either library, learn a proposer, or demonstrate recovery from biological measurements. Future tests should include multiple simultaneous edits, wrong priors, unfamiliar combinations, a matched-compute neural model and a separate confirmation set. PWM500 and experimental transfer are pending.

The idea of writing initial neural structure from a domain theory and subsequently expanding it has precedents in [KBANN](https://pages.cs.wisc.edu/~shavlik/abstracts/towell.aij94.abstract.html) and [TopGen](https://ijcai.org/proceedings/1993/188). For state-weighted predictions see [Bintu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3482385/).

## Replay

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Run from this directory. Both corrected result files reproduced byte for byte on repeat here. Seeds regenerate all inputs. No downloads are required.

```bash
nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 sh -c 'python pilot.py && python contest.py' > replay.log 2>&1 &
```
