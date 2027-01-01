# Can disagreement locate a missing distinction?

1 January 2027 · Research branch `hasa-backward-forward` · [Three-page brief](Hidden_mercury_levels.pdf) · [Lean 4](Residual.lean) · [Numerical results](out/audit.json) · [Gap predictions](out/gaps.json)

**The same physical effect can be obvious in one representation and invisible in another.** Changing one energy moves every line touching that level consistently. All loop sums remain unchanged. Merging two distinct levels can instead create a loop that exposes the separation between them. Detecting a conflict, locating it and predicting its size are three different tasks.

## An intervention on real measurements

We reused the [151 measured lines and assignments](../data/observations.tsv) of the [mercury benchmark](../README.md). Source [NIST ASD 5.12](https://doi.org/10.18434/T4W30F), Kramida, Ralchenko, Reader and NIST ASD Team. We used observed air wavelengths and their quoted uncertainties. No tabulated energies or calculated Ritz wavelengths entered the numerical model. The analyst had access to the catalogue. The [masking plan](PLAN.md) preceded the first masked scores and the [anonymous decisions](https://github.com/jutaipal/self-abstracting-networks/commit/5fcd23c18845eab63e19d81dc19e16bd21960a90) preceded the key join. The [follow-up](GAPS_PLAN.md) was specified after seeing aggregate detections and before calculating gap errors.

[Masking](mask.py) merged two assigned states with matching ion, configuration and term but different J, one pair at a time. Each panel had its own hashed names and line order. Parallel edges and the one self-loop were retained. The [diagnostic](locate.py) sees only oriented endpoints, wavelengths and uncertainties. The hypothesis of one extra state with a single energy difference is supplied. No quantum number is inferred. The numerical task reuses the fixed reciprocal vacuum wavelength and signed traversals of the earlier SC and urHASA adapter. Direct reciprocals agree. This tests the representation and decision rule, with no human or AI performance attribution.

### Was the location recovered?

| Rule | Correct of 70 | Wrong | Abstain |
|---|---:|---:|---:|
| Nominal uncertainties | 0 | 0 | 70 |
| Triple uncertainties | 7 | 0 | 63 |
| Only repeated connections or a self-loop | 7 | 0 | 63 |
| Always select a best fitting split | 32 | 38 | 0 |

The last rule breaks ties by anonymous names and signature order. Its score can depend on that choice. The graph shortcut assumes a simple original graph. Six of the seven relaxed calls coincide with it. The shortcut alone flags a self-loop, also explicable by a single misassigned line. The relaxed rule alone locates the pair illustrated below. A rule that always abstains also avoids false calls. The primary test failed to demonstrate useful identification.

* **Ideal limit.** Of 36 neutral and 34 ionised cases, 5 have no signal, 58 are indistinguishable from one faulty line and only 7 uniquely locate the vertex under the candidate assumptions, all in Hg II. This counts exact nonzero separations independent of measurement precision and without using the simple-graph prior. [Direct graph cuts](audit.py) agree with the exhaustive signatures for 70/70 cases. Disconnected endpoints have no fixed separation. If deleting one edge disconnects them there is a one-line explanation. If deleting a third vertex disconnects them the distinction can be placed at that vertex instead.
* **Why the observed failure?** In Hg I two masks pass the null and 34 allow a bad line. In Hg II all 34 reject every candidate. The *original* Hg II graph has a joint statistic of 67.59 for 11 independent cycle coordinates, above the 99% threshold of 24.72. Restoring the correct labels returns this same statistic. Hg I gives 11.09 for 8 coordinates against 20.09. The quoted errors, independence assumptions, air conversion, assignments or latent model may be inadequate. The data do not tell us which. The prespecified threefold sensitivity check permits additional scatter. It changes the acceptance rule, not the measurements.
* **Controls.** Among 151 individual line offsets, 101 are invisible, 41 have a signature shared with other lines and 9 are uniquely distinguishable among single-line errors. A single-line error is itself also representable by splitting one incidence. In 148 synthetic reassignments and 3 offsets where no alternative upper level was available, zero triggered a unique split on fitted or actual backgrounds. Coherent shifts of each of 140 levels cancel exactly. Independent Gaussian simulations around a consistent fitted spectrum produced one false location in 8,192 panels at nominal scale and none at triple scale. These controls do not simulate calibration drift.

### A concrete witness

After scoring we selected the one relaxed call missed by the graph shortcut, Hg II case `8c7c6b340efc3c3d`, assigned J = 11/2 and 7/2. Let w be the reciprocal vacuum coordinate in inverse centimetres from an air wavelength in nm. Two routes share only the merged state and no lines.

| Signed combination | Gap in inverse cm | Propagated uncertainty |
|---|---:|---:|
| w(509.8559) − w(521.6382) | 442.88087 | 0.01596 |
| w(510.0946) − w(528.0146) + w(520.5868) − w(514.6289) | 442.82261 | 0.02234 |

Each route should give zero under the merger. Their nonzero estimates differ by 0.05827 inverse cm, or 2.12 combined nominal standard errors assuming independence. They share experimental origin. A systematic effect or multiple mistakes can violate the single-cause interpretation.

### Can we predict the size?

[Exploratory test](gaps.py). Supply the merged site. For each neighbour with two lines to that site, hide both measured wavelengths together. Predict the absolute separation from the median absolute signed gap at remaining double-line neighbours. This calculation uses the [Ritz principle](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html) directly. Six pairs qualify, all in Hg II. This subset differs from the seven detections.

| Estimate | Mean absolute error in inverse cm, equally weighted pairs |
|---|---:|
| Single unresolved level | 550.801 |
| Median of pair medians from other pairs with no shared levels | 405.775 |
| Same separation transferred across neighbours | 0.05207 |

Worst absolute error was 0.11872 inverse cm. Revealing the shorter wavelength as an anchor in a separate task gave 0.00147 nm mean absolute error on the longer one, versus 1.40194 nm transferring a wavelength difference directly. A conditional splitting prediction does not give either absolute wavelength on its own.

The [15 folds](out/gaps.csv) use 21 distinct lines, **all from L11760**. Five pairs yield two reciprocal checks apiece. Different pairs can reuse lines. Each of [999 controls](out/permutations.csv) shuffles the unique used lines within reference once and reuses that map in every fold. None matched the observed mean error. The control breaks the physical assignment and tests dependence on that assignment. It gives no independent experimental replication. Prior selection of spectroscopic assignments using combination rules could favour the result.

## What is proved and what is computed

Let B be the edge-by-vertex incidence matrix, C a fundamental cycle matrix and y the observed vector in the chosen coordinate. Write the model as y = Bf + p + noise. Since CB = 0, coherent changes of f vanish. Two exact explanations p and q for the same readings are interchangeable precisely when p − q is itself a difference of potentials, given a fit to one. This identifies a limitation of **loop checks**. A prior prediction of f could still detect a coherent change.

[Seven Lean results](verified.txt) use integer ticks, arbitrary directed multigraphs and signed walks. With deterministic per-edge error bounds, every loop that exceeds its summed allowance must meet the support of the correction. Two such loops with disjoint lines rule out a single bad measurement. If they share only one state, any correction local to a single state must be there. These are necessary conditions. A physical mechanism need not exist or be unique. Lean does not verify the catalogue, floating point code or distribution of errors.

For a split at v, p is a scalar times the selected signed endpoint occurrences at v. For a line error it is a scalar times a coordinate vector. Enumerate C times every such pattern up to reversal, omitting bridge incidences. For each signature minimise the squared whitened residual over its amplitude, using covariance C diag(σ²) Cᵀ with first-order uncertainty propagation. Keep every explanation within a single joint 99% noise ball with dimension rank(C). At the larger scale its squared radius is multiplied by nine. Call a site only if the null and all one-line explanations fail, at least one split fits, and every fitting split uses the same node. This is a compatibility region, not a posterior probability or an MDL model comparison. The exhaustive algorithm stops above 21 active incidences per vertex.

## Audit and reproduction

[Answers](out/answers.csv) · [Decisions](out/decisions.csv) · [Line controls](out/lines.csv) · [Noise outcomes](out/noise.csv). Noise codes 0–4 mean consistent, line possible, several nodes, no fit and located, respectively. Seed 20270103 for masking and noise, 20270104 for shuffles and 20270105 for the invariance test. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Lean 4.16.0. From the project root run

```sh
nohup bash benchmarks/urhasa/backward_forward/common_present/physics/loops/residuals/replay.sh > /tmp/mercury-replay.log 2>&1
```

Two replays matched byte for byte. Independent weighted least squares reproduced the joint statistics. The 140 gated decisions survived new vertex names and edge order. [Synthetic tests](checks.py) cover two failed loops, a bad line, misspecification, a tree and a self-loop. The existing urHASA, Semantic Composer and backward-forward suites passed 34 tests. No shared API changes. [Report source](brief.py) uses ReportLab 4.4.10 and hashes the concatenated output JSON files in filename order.

* **Goal** — Locate a hidden physical distinction and predict an independent measurement.
* **Where I stopped** — The blind nominal test made zero calls. The gap test supplied the site and reused one experimental source. An advantage over ordinary spectroscopy remains untested.
* **Clues toward a solution** — Distinct measurement paths can constrain a missing state. Shared errors can imitate it. Any explanation that simply changes the freely fitted potentials escapes the test.
* **Likely unlock** — Independent calibrations and a new observable that constrains an energy directly. Replace the Gaussian error model when a calibration covariance is available.
* **Smallest discriminating experiment** — Freeze a candidate site and gap on one source. Have a second laboratory measure a third route with independent assignments and calibration. Score the signed gap, uncertainty and abstentions against standard Ritz fits and a calibration-error model.

Research question by Jussi Taipale. Analysis, implementation and proofs by OpenAI Codex (GPT-6). Evidence concerns recovery of known distinctions under deliberate masking. It establishes no claim about the number of fundamental axiom sets, the origin of physical pieces or quantum gravity.
