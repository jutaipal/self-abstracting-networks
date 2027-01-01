# H-ASA generates a contradiction and selects a measurement

[Follow-up on the 20 omitted-law errors](language/README.md) · H-ASA revises its gate language, requests precision and tries to falsify confirmed explanations.

1 January 2027 · [Protocol](PROTOCOL.md) · [Stage](../../../../../san/hasa/contradiction.py) · [Experiments](out/designs.json) · [Independent audit](out/check.txt)

**The stage identified the relevant actuator or pair among eight anonymous columns in all 32 synthetic panels.** In each panel two or four rules agreed on every binary training and confirmation observation. H-ASA generated a continuous experiment that separated all surviving rules. A single simulated reading with bounded error then selected the correct rule in every one of the 96 in-library continuations. When the relevant inputs were removed the stage reported unresolved conflicts in all 32 panels.

The distinction matters. H-ASA identified an omitted variable constructed from recorded settings. With the settings absent it could infer a need for at least two states but could not name or measure their physical cause. The experiment tests a restricted mechanism class. It gives no evidence for a particular theory of gravity.

## What changed

The [previous resolver test](../CONFLICT.md) supplied two functions, a menu of three experiments and simulated responses. Here the simulator stays outside the [new projector method](../../../../../san/hasa/math_graph_projector.py). The stage sees replicates, actuator columns, an independent confirmation panel and bounds. It gets no input indices, formula, gate location, list of experiments, generator or test labels. The supplied assumptions are important. The primary coordinate is known. Training controls are binary and a mechanism can be switched off to a zero baseline. Continuous interventions on the recorded controls are permitted.

1. **Find a contradiction.** At each repeated input, intersect the allowed output intervals. A pair further apart than twice the error radius needs at least two predictions. To find the minimum number of states for that input, take the lowest remaining right endpoint and cover every interval containing it. Any solution needs a point in that first interval. Moving its point to the right endpoint cannot lose another interval it covered. Repeat on the remainder. This is a necessary count under a deterministic bounded-error assumption. Noise beyond the bound can create spurious conflicts.
2. **Find a missing control.** Screen individual columns and pairwise products, minima, maxima and absolute differences, also trying the opposite polarity. Eight actuators give 240 proposals. Require a neutral arm and compatible active replicates. Collapse active replicates by input before fitting H-ASA's empirical math projector. Cache identical activation patterns. A single fitted response graph per panel sufficed here.
3. **Generate counterpredictions.** Insert a multiplication by the proposed control after each nonconstant node of the learned graph in turn. Retain every placement meeting the error limit on discovery and then confirmation. Thus a switch can act on the input, an internal computation or the output. Keep distinct implementations that agree at training endpoints. No bit minimum is claimed for these modified graphs.
4. **Design the trial.** Draw 4,096 continuous settings within the supplied bounds and maximise the smallest pairwise output gap. With total allowed error r, gaps strictly greater than 2r make the candidate intervals disjoint. This provides unique identification only if a survivor is correct within r. A missing robust split in the search budget returns no proposal. The search gives no global optimality guarantee. An optional feasibility mask handles restricted designs. Reject readings outside all intervals.

## An experiment chosen by the stage

In panel 74301_phase_2, the stage found columns 0 and 6 despite column 2 copying column 0 throughout discovery. Confirmation broke that correlation. The fitted response was f(x) = (1 − cos x)/2. For binary settings u and v, the product and minimum coincide. Modulating x or modulating f(x) also gives identical training answers. The proposed setting used x = 3.875028, u = 0.749256 and v = 0.752439.

| Derived control b | Predicted f(bx) | Predicted b f(x) |
|---|---:|---:|
| Product | 0.7880 | 0.4913 |
| Minimum | 0.9859 | 0.6529 |

The smallest gap is 0.1351. Even after allowing ±0.025 measurement error plus 1e-9 numerical tolerance on each side, 0.0851 remains. All four possibilities were simulated at that same setting. These are counterfactual outcomes of one design.

## Scores and attempts to falsify

[Panel scores](out/panels.tsv) · [Readings](out/worlds.tsv) · [Ablations](out/ablation.tsv) · [Nulls](out/null.tsv) · [Raw endpoints](out/endpoints.tsv.gz) · [Fresh predictions](out/test.tsv.gz)

| Test | Result |
|---|---:|
| Correct single control or pair after confirmation | 32/32 panels |
| Designed setting separates every surviving rule | 32/32 |
| Uniform random setting separates all, single control | 62.84% |
| Uniform random setting separates all, two controls | 11.96% |
| Binary settings separate all | 0/32 |
| Pick first confirmed rule before querying | 32/96 continuations |
| Direct pooled H-ASA fit on discovery | 2/96 |
| One new reading plus confirmation | 96/96 |
| Any surviving explanation after within-input shuffles | 0/608 panels |

Eight paired seeds 74301–74308 each support four related panels. There are two response families, the two-path phase contrast and a square, each with one or two relevant controls. Each panel has 96 discovery and 36 confirmation coordinates with eight rows each. All control columns are balanced within each coordinate. A deliberately correlated proxy is broken in confirmation. There are 256 fresh continuous test settings per continuation. The raw baseline receives all columns, including the proxy, on discovery. The first confirmed rule is the matched no-query baseline. Random fractions use an independent set of 4,096 settings per panel. The selection seed adds 10000 to the panel seed, the random baseline adds 20000, shuffles add 30000 and reading noise adds 40000.

The four panels within a seed share random draws and the multiple continuations reuse an endpoint table. The 96 outcomes measure coverage across dependent alternatives. The [audit](check.py) independently recalculated the winning designs and 24,576 predictions with maximum absolute error 6.67e-16 or less. Discovery and confirmation inputs are disjoint. The learner sees the primary coordinate and a fixed neutral-state convention. Candidate operators deliberately include the simulated mechanisms. We tested noise on the new reading only.

Omitting pair operators left all 16 pair panels unresolved. Keeping the proxy identical through confirmation left two or three distinct input sets. Removing true columns left no explanation, even with proxies available. Every constant-output control produced no conflict. Each of 19 shuffles per panel permuted labels within primary-coordinate groups, preserving the empirical conflicts and the actuator dependence structure.

### Failure outside the library

An exploratory [stress test](stress.py) changed b to b + 0.5b(1−b), preserving every training endpoint. A noiseless measurement rejected all candidates in 76/96 cases. **In the other 20 cases a wrong candidate survived.** A sharper counterexample replaces b by b + 0.5b(1−b)(b−b*), where b* is the proposed control value. All 96 cases then match both the endpoints and the chosen reading while differing elsewhere. This second construction is adversarial. It proves non-identifiability for unrestricted continuous responses. [Full results](out/stress.tsv)

**Goal** · Distinguish rival explanations without assuming the library is complete. **Where I stopped** · A single query cannot certify a model family against arbitrary endpoint-preserving alternatives. **Clues** · Curvature survived the nominal test even without readout noise. **Likely unlock** · Keep a misspecification alternative and require independent predictive checks before accepting a mechanism. **Smallest discriminating experiment** · After selection, test a second interior level chosen to amplify a bounded curvature residual, without refitting to the second outcome.

## API and replay

The branch contains the projector and its two local dependencies from [65ebd3ce](https://github.com/jutaipal/self-abstracting-networks/tree/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/hasa). The added method is opt-in. The original shared API branch and main are unchanged. From the repository root use the following call with discovery and confirmation arrays. Each Z is a binary matrix, x and y are vectors, and bounds contain one interval for x followed by intervals for the controls.

~~~python
from san.hasa.contradiction import Panel
from san.hasa.math_graph_projector import UniversalMathGraphProjector

fit = UniversalMathGraphProjector().fit_contradictions(
    Panel(x, Z, y), Panel(x_confirm, Z_confirm, y_confirm), error=1e-9)
trial = fit.design(bounds, radius=0.025000001, seed=84301)
if trial is not None:
    print(trial.settings, trial.predictions, trial.margin)
    # After measurement, trial.compatible(reading) returns indices into fit.rivals.
~~~

Reproduce from this folder with Python 3.12.16 and NumPy 2.3.5. No network access is needed.

~~~bash
nohup bash replay.sh >replay.log 2>&1
~~~

Eight unit tests passed. A clean single-thread replay reproduced all nine result files byte for byte in 20 seconds with peak child RSS about 93 MiB on the test host. Replacing the three projector modules in the previous clock and phase run with these branch versions also preserved all 26 prior outputs. [Simulation](worlds.py) · [Evaluation](pilot.py) · [Input hashes](INPUTS.sha256) · [Output hashes](OUTPUTS.sha256)
