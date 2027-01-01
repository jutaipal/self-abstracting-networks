# From interaction graphs to physics predictions

**Follow-up** · [Two readings without a phase anchor](unanchored/README.md) · [Can an observer see hidden dynamics through the projection?](unanchored/observer/README.md)

1 January 2027 · [Protocol](PROTOCOL.md) · [Graph invariants](out/topology.tsv) · [Predictions](out/transfer.tsv) · [MDL comparison](out/mdl.tsv) · [Replay](#replay) · [Earlier two-source experiment](../README.md)

**A reusable loop rule emerged. The evidence does not identify one underlying theory of quantum mechanics and gravity.** The graph and its local transformation tables determined the phase combinations that survive arbitrary choices of local reference. Weighted simulations then identified the cosine response and inverse-distance kernel in a supplied family. Without calibrated phases a change of scale produces exactly the same interference and different predictions for the separate parts. Even with calibration the static gravitational clock needs an extra law.

The best full program under the primary code cost **182 bits**. Keeping the quantum, acceleration, clock and joint-clock rules separate while sharing just the path formula also cost **182 bits**. Most compression came from reusing one rule on different loops. Changing the code changed the winner.

## What the graph supplied

[urHASA](../../../../../../san/hasa/urhasa) was imported unchanged from [e0cbb45](https://github.com/jutaipal/self-abstracting-networks/tree/e0cbb45e29595de68495887b20969043ce5cb7ad/san/hasa/urhasa), including its existing codec dependency. It is the actual finite discovery API. Its job here is learning the local translations. [Rational elimination](extract.py), the [finite action search](discover.py) and the [packet compiler](codecs_physics.py) are additional research code outside urHASA.

The input is a graph of interaction edges. Vertices represent local paths. For each edge we observe which vertex operations affect its value. Supply complete anonymized tables for two binary actions on five phase labels. The target algebra has only subtraction modulo five. No symbol or value correspondence, path partition, incidence signs or desired coefficient vector is passed to discovery. urHASA found four compatible value maps on each seed. All give the same operation translations. The arbitrary scale on this finite carrier is invisible to those operations. The translated actions have the form x + ky with k = ±1. We choose the least-magnitude signed lift to continuous shifts. Finitely many observations cannot exclude k + 5 or an arbitrary nonlinear extension.

From the translated coefficients construct a matrix B with vertices as rows and edges as columns. Under a reference shift a, an edge vector θ becomes θ + Bᵀa. The condition for a linear expression wᵀθ to survive every such change is exactly Bw = 0. The proof is that the change equals (Bw)ᵀa for every a. Compute a rational basis and clear denominators. For wrapped angles evaluate the corresponding complex exponentials. This characterizes the linear invariant space and supplies integer witnesses. It does not enumerate all possible nonlinear observables.

For the scrambled four-edge ring in seed 75101 the program found (1,1,−1,−1). Restoring conventional configuration order gives, up to sign,

$$
\Phi = \theta_{00}-\theta_{01}-\theta_{10}+\theta_{11}.
$$

This time the coefficients were inferred before consulting the earlier result. An interaction assignment is an edge between two local paths. Treating the four numbers as values at four unrelated vertices would pose a different problem.

| Graph | Edges | Independent linear invariants |
|---|---:|---:|
| Open path | 7 | 0 |
| Triangle | 3 | 1 |
| Simple rings | 4, 6 or 8 | 1 |
| Chorded six-cycle | 7 | 2 |
| Two disconnected rings | 10 | 2 |
| Complete bipartite 3 by 3 | 9 | 4 |
| Eight-cycle with four chords | 12 | 5 |

The oracle checked annihilation and rank using the hidden directed graph. Across nine shapes and eight seeds the maximum drift under 128 fresh continuous rephasings each was 5.33 × 10⁻¹⁵. Reversing a single orientation can change the invariant with identical undirected connections. Allowing every edge its own independent shift kills every nonzero linear invariant. [Raw tables, maps and bases](out/invariants.json) · [Tests](test_graph.py).

## Can an invariant recover the two physical rules?

The [generator](terrain.py) assigns distances and measured edge phases in radians, corrupted by random vertex offsets and wrapped modulo 2π. It generates the final scalar using a complex product along a walk. This is a synthetic intervention resource. Raw phase readings in a calibrated unit are a much stronger input than an intensity alone. Mass, time, distance and their units are specified. Neither the finite dictionary nor connectivity gives these quantities a physical meaning.

For each of seeds 75101–75108 use 48 collinear four-edge graphs with all sites of one body to one side of the other. Test 729 edge laws with exponents a,b,c ∈ {0,1,2}, p ∈ {1,2,3}, and ℓ,k ∈ {−1,0,1}.

$$
\theta_e=m^a M^b t^c(r_e^{-p}+\ell r_e+k) + \mathrm{local\ shifts}.
$$

Require agreement on the complex invariant to 10⁻⁹. Separately compare cosine, double-angle cosine, cosine squared, absolute sine and a constant readout. This is a search among explicit candidates. It presupposes a common scale and an additive interaction structure. It does not infer Hilbert space, the Born rule or a field equation.

**The first geometry concealed a force.** In a line with each right-hand site beyond every left-hand site, rᵢⱼ = bⱼ − aᵢ. Both the linear term and a constant disappear on the loop. Nine edge laws pass in each run. Their derivatives predict different accelerations. The experimenter searched 512 transverse layouts per seed and chose the one with the largest minimum difference in predicted scalar signals, grouping constant offsets. In the primary world the median chosen gap was 0.908, versus 0.0152 for the median within-seed random setting, aggregated across seeds. One noiseless answer removed all spurious linear terms. Three constant offsets remain exactly indistinguishable. Set k = 0 solely as a reference convention.

All eight primary runs selected mMt/r and cosine. Changing the generator to mMt/r² and double-angle cosine recovered those different choices on all eight paired runs. In 99 permutations within each seed and world no edge fit passed after shuffling the entire measured phase record across independent graphs. A separate response shuffle also gave zero passes. The seed is the replication unit and the two worlds share layouts. [Inputs](out/mixed.tsv.gz) · [Fits](out/fit.tsv) · [Interventions](out/interventions.json) · [All survivors](out/rules.json) · [Null control](out/null.tsv.gz).

## What transferred without fitting the pure tasks?

The [frozen predictions](out/heldout.tsv.gz) use the same earlier simulator families as the [clock](../../README.md) and [source](../README.md) studies. Their formulas were known to the investigator. No target from those studies enters discovery. This is conditional reconstruction on known benchmarks.

| Held-out target | Cases | Maximum absolute error | Extra input or assumption |
|---|---:|---:|---|
| Primary 4-, 6- and 8-edge interference | 3,072 | 1.43 × 10⁻¹⁴ | Distances, topology and translated actions |
| Alternate-world interference | 3,072 | 3.76 × 10⁻¹⁴ | Same interface, changed simulator |
| Earlier pure quantum contrast | 288 | 0 | Calibrated dimensionless phase |
| Normalized inverse-square acceleration | 1,024 | 0 | Take the negative radial derivative of the positive kernel |
| Earlier complex single-source controls | 1,024 | ≤1.60 × 10⁻¹⁴ per component | Signed radial difference and quadrature convention |
| Static clock from the weak linear extension | 288 | 0.25689 | All 288 miss |
| Joint clock with the linear extension | 720 | 1.98547 | All 720 miss |

The exact static law G(z) = √z and the linear law (1+z)/2 agree in value and first derivative at z = 1. The weak graph data have no higher-order compactness information. Supplying √z and substituting the rate inside Q(xG(z)) restores clock accuracy to 8.89 × 10⁻¹⁶. This is an additional choice, explicitly encoded in the full comparison. The idealized graph result leaves the previous [rubidium reconstruction failure](../out/observations.tsv) unresolved.

### What if only the interference is observable?

This [post hoc ablation](ablate.py) uses the 48 line settings and 16 fresh transverse ones selected without phase information. Allow the overall coefficient to be ±1/2, ±1 or ±2, with the constant offset factored out. In every seed exactly four combinations pass the scalar measurements. In the primary world,

$$
\cos(\Phi)=\cos(-\Phi)=\cos(2(\Phi/2))=\cos(2(-\Phi/2)).
$$

They agree on **every** possible layout. Yet the unscaled and double-frequency readouts predict −1 and +1 at a separately specified phase π. The inferred normalized force also changes. Fixing the positive phase unit in advance or checking direct calibrated edge phases reduces this set to one. This is a resource ablation, not a discovery of the phase unit. [Alternatives](out/without_phase.tsv) · [Calibration check](out/grounding.tsv).

## MDL with equal predictions

The packet comparison uses programs for a fixed interface with known input roles, units and output order. The weak suite covers Q, normalized acceleration, the real single-source contrast and the 4-, 6- and 8-edge contrasts. The full suite also reproduces G and the combined clock. The imaginary quadrature, alternate world and apparatus summaries are external checks outside this packet. No test residuals are stored. The error limit is 10⁻⁹. These are conditional model lengths, not lossless archives of laboratory data.

[Packet compiler](codecs_physics.py) · [Decoder](decoder.py) · [All bitstrings](out/packets.json) · [Individual lengths](out/lengths.tsv) · [Summary](out/mdl.tsv)

| Full suite in bits, primary prices | Math | Graph | Mixed |
|---|---:|---:|---:|
| Independent outputs, explicitly unrolled | 517 | 732 | 525 |
| Joint, explicitly unrolled, median | 517 | 539 | 445 |
| Independent outputs, indexing allowed | 377 | 524 | 385 |
| Reuse the path formula only, indexing allowed | 182 | 242 | 187 |
| Joint, indexing allowed | **182** | 225 | 183 |
| Joint, indexed, alternate prices | 177 | 225 | **174** |

For the weak suite the primary joint indexed costs were **147, 186 and 148** bits. The path family includes a two-path contrast, followed by three closed geometries. Sharing that one indexed formula saves 195 bits in both the weak and the full math packets. Sharing across all tasks adds zero savings to that math program. The mixed full packet can also reference the square root inside the combined clock. Under alternate prices this saves three bits over the best separate-family baseline. The gain involves reuse of a supplied clock function. It gives no evidence for a new common physical law.

**Representation matters.** The physical graph used to discover invariants and a program's computational DAG are different graphs. To compare equal predictions, the DAG uses the same arithmetic and function primitives as the formulas. A bare connectivity list has no executable rule for a phase, clock or acceleration and cannot meet the predictive requirement. This experiment does not compare a standalone combinatorial theory of gravity with all possible mathematical theories.

- **Math** encodes ordered prefix trees. **Graph** encodes an explicit acyclic list of unique compound nodes, operator codes, references and result slots. **Mixed** enumerates subsets of repeated compound expressions as named definitions and inlines the rest. The order is fixed by first postorder appearance. No global optimum over algebraic rewrites or all possible languages is claimed.
- Each packet pays eight header bits and 29 bits for the two translated operation trees and one of the equivalent five-label maps. The shipped translation is audited but unnecessary to execute a model already containing signed edge addresses. Removing it saves 29 bits uniformly. The index option is available in every language. It charges a summation operator, body, and **20 sign bits** for 2+4+6+8 input slots. The decoder pairs the positive and negative positions in order. Unrolled programs instead pay for the individual slot references. Edge assignment is transmitted, even when a geometry was used only for transfer.
- The primary price is five bits per formula token, with extra reference index bits. On the second schedule operators cost four, terminals six and references two plus their index. Graph operators always cost three plus explicit wiring. The method and price schedule are in the header. The 182-bit packet consists of 8 header, 29 translation, 20 assignment and 125 body bits. One fixed [interpreter](decoder.py) adds 31,879 bits for raw UTF-8 source plus a self-delimiting byte count, conditional on Python and NumPy. Thus the primary joint totals including this decoder are 32,061, 32,104 and 32,062 bits. Inputs, assay semantics and search software are given. In particular cosine and square root have numerical implementations in the shared runtime. The model rankings are sensitive to these conventions.
- The unrolled joint cost varies with the permutation of edges. Graph ranged from 494 to 554 bits and mixed from 404 to 456. The indexed lengths were constant over the eight labelings. Choosing a new primitive that hard-codes an entire simulator for free would make the comparison meaningless.

## Replay

Run inside this directory.

~~~bash
nohup bash replay.sh > replay.log 2>&1 &
wait $!
tail -n 10 replay.log
~~~

[Inputs](INPUTS.sha256) · [Outputs](OUTPUTS.sha256) · [Tests](test_graph.py) · [Audit](out/audit.txt) · [Per-packet checks](out/decoded.tsv)

Python 3.12.16 with NumPy 2.3.5, one BLAS thread. A clean [offline replay](replay.sh) took 18.8 s, peak child RSS 38,344 KiB here. Six unit tests passed. All 576 packets decoded and reproduced their intended targets with worst absolute error 1.48 × 10⁻¹⁴. Repeated evaluation of the same points across packets provides no extra statistical replication. Every stored output matched byte for byte. The same source branch retains the earlier physics results. This is a specific physics test, with no transfer claim about the separate learning benchmarks.

## Remaining question

**Goal** — identify a physical relation that saves description length across domains even after sharing repeated measurement geometry.

**Where I stopped** — the static clock continuation is unconstrained, and the phase scale in the scalar-only experiment is unidentifiable. The weighted simulations assume the needed geometry and readout vocabulary.

**Clues toward a solution** — transverse layouts expose a hidden linear force. They cannot distinguish a rescaling of the kernel compensated by a rescaling of the readout. Calibrated clocks can distinguish strong-field continuations in simulation.

**Likely unlock** — independently calibrated phase and acceleration observables with a shared mass, length and time standard. Test a generative law for the metric at several compactness values, including an observable beyond first order, and charge for its translation.

**Smallest discriminating experiment** — use one signed phase calibration at a nonzero, unwrapped phase to split the scale aliases. In a separate simulated clock check at z = 1/4 the two continuations predict 1/2 and 5/8. An error radius below 1/16 separates those hypotheses. It would not establish uniqueness beyond them.
