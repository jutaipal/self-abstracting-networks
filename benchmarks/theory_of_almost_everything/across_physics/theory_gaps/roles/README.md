# Can an observer tell a graph from a continuous additive rule?

2 January 2027 · [Question and plan](PLAN.md) · [Locked designs](Lock.md) · [Lean audit](proof.log) · [Prompt record](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-roles.md)

**No observation of these labelled transitions can establish that the underlying carrier is discrete.** A graph assigns one number to a state, whether it is the end of a transition or the beginning of the next one. A continuous additive rule can do exactly that too. An experiment can test an additional prediction, such as whether the two uses of the same state differ by a specified amount.

## What is observable

The [earlier rectangle](../spacing/README.md) uses two start states and two different end states. A continuous affine surface reproduces its four corners. To go beyond those corners one must say how the rival extends. Here the observer knows which endpoints coincide and can measure additional forward transitions. There is no independently calibrated position, regularity bound or apparatus for sampling between states. The two proposed extensions are

* shared state values, giving a reading of $p(j)-p(i)$ on $i\to j$,
* two functions, giving $F(j)-H(i)=H(j)-H(i)+d(j)$, where $d(j)=F(j)-H(j)$.

The second class contains the first. More strongly, **even different functions are invisible on a rectangle** when no state plays both roles. One can assign the departure values to one set of states and the arrival values to the other. A continuous function can interpolate the finitely many assigned values on distinct scalar labels by straight line segments. Lean proves exact agreement at the original samples on every positive integer refinement, in units of one subdivision. The real interpolation is a mathematical extension of this finite argument. No limit, singularity, special zero or quantum dynamics is needed. Supplying an external coordinate and restricting slopes or insisting on one specific affine extension across new experiments would change the question.

### Exact discrimination before measuring

[Walks.lean](Walks.lean) proves the integer difference constraints criterion on finite vertices with reversible arcs, including disconnected components. [Observer.lean](Observer.lean) applies it to all possible internal readings. An edge can have any integer error within its closed radius $r_e$ in either explanation. Each rival can fit its own unknown state values. For each allowed shift pattern $d_e$ put two costs on a measured edge, $d_e+2r_e$ forward and $-d_e+2r_e$ backward. Backward means subtracting that reading. It costs no extra physical transition.

**A perfect decision is possible exactly when every rival pattern has a negative closed walk.** Equivalently some loop for each pattern has an absolute signed shift sum strictly greater than twice its sum of error radii, counting traversals. Different rivals may need different loops. A role shift gives $d_e=d(j)$ and an unknown relative meter offset adds a constant to every shift.

To see why, two candidate predictions admit the same reading on each line precisely when their difference lies within twice its radius. Subtract their state values and these are difference constraints with the given arc costs. Summing around a negative loop contradicts feasibility. Without such a loop, shortest path values yield a feasible potential and the intersecting integer intervals give a common table. [The policy theorem](Observer.lean) shows that even a terminating adaptive observer can receive this same table in both worlds. Repeating a measurement may preserve its error. No independent sampling law is assumed.

[Minimum.lean](Minimum.lean) proves that any two distinct readings on a simple directed menu without loops or opposite pairs admit an exact potential. On three lines

$$
 y_{ab}+y_{bc}-y_{ac}=d(b)+\text{signed measurement error}.
$$

For a calibrated meter and minimum absolute gap $m$, three suffice exactly when $m>2(r_{ab}+r_{bc}+r_{ac})$ on this triangle. Equality permits a tie. A particular observation can be decisive below the worst-case threshold. [Catalogue.lean](Catalogue.lean) separately proves the **after-measurement** test on arbitrary closed integer intervals. Give edge $i\to j$ upper cost $U$ and reverse cost $-L$ for $[L,U]$. A separate-role fit alone is possible exactly when the shared graph has a negative walk and the graph with separate copies of arrival and departure states has none. Both models can fail.

## What urH-ASA designed

[Search](design.py) uses the unchanged ExperimentalUrHASA probe writer, designer and compatibility routine. We supplied four ordered states, the possible lines, the rival family, signed addition and subtraction, and a unit price per new line. No path identities or spectra were supplied to the writer. The wrapper enumerates edge subsets in cost order. The writer cancels unknown state values and, where required, a common offset. It chooses contrasts that separate the two labels. [Results](design.json) are exact minima for these **fixed batches and assumptions**, with errors of ±1, changes of ±12, and a zero reference.

| Allowed departure from shared values | Fewest readings | What the measurement detects |
|---|---:|---|
| Includes a tied continuous copy | Impossible | Same readings everywhere |
| Known middle state or uniform change, calibrated | 3 | One two-step path minus the direct line |
| Exactly one of two middle states changes, even with unknown offset | 4 | Two two-step paths give the difference of the two changes |
| One or both middle states change, calibrated | 5 | Two triangles sharing a line detect either sign, including cancellation |
| Both can change equally and the offset is free | Impossible | A constant change is absorbed into the offset and endpoint values |
| Uniform change, only a three-step path and a direct line available | 4 | Sum of the two changes |

Two known legs need just one closing measurement. Starting with the old rectangle, one extra connector tests a uniform change, two test both interior states. Only 2 of 82 fresh packed rectangles and 3 of 290 earlier ones had any such connector. A missing line supplies no evidence of a zero reading. Reverse transitions, self-queries or additional calibrations could change the minimum.

An independent difference-constraint solver supplied [explicit collisions](certificates) for 405 cheaper or impossible subsets across 13 tasks, including the gap of 6 at the touching boundary. [Replay](bench.py) checked those tables and every feasible design on 256 replicates per model row and seed, 742011 and 742057. All [20,480 in-model classifications](runs/summary.json) were correct. The interpolated copy produced identical inputs. An omitted meter offset of +12 on shared-state data caused **512 false calls in 512 trials** of the calibrated uniform-change test (742093). The equal-length paths cancel a common additive offset in the reported units. They cannot detect equal role changes, and do not protect against line-dependent calibration errors.

## Observed atomic spectra

[Sources](sources.json) and [input hashes](DATA.sha256) identify the NIST Atomic Spectra Database extracts. See [NIST line data fields](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html). We froze the design before obtaining eight further neutral spectra, He, C, N, O, Ne, Na, Ar and K. Earlier spectra H, Fe, Mg, Ca, Ti, Cr, Co and Ni are retrospective. [Selection](spectra.py) used only observed-line availability and categorical configuration, term and J at each endpoint. It excluded incomplete identities, self-edges and duplicate endpoint keys and packed disjoint states within each element and template in lexical order. Reversing input order gave identical panels. The values, numerical energies and calculated Ritz wavelengths never choose the panels. The endpoint assignments themselves may incorporate spectroscopy and earlier fits.

For each panel we masked one observed wavelength and predicted its reciprocal from the other lines. We used $10^7/\lambda$ in inverse centimetres for vacuum nm, rounding points to millionths and interval endpoints outward by exact rational arithmetic. The full nonlinear reciprocal of each wavelength interval was used. Quoted uncertainties multiplied by 1, 2 or 4 are **sensitivity assumptions**. They carry no guaranteed joint coverage. The table counts intervals admitting a zero loop residual. Medians use all panels, including those without complete uncertainties.

| Spectra | Comparison | Panels | Complete | 1× | 2× | 4× | Median absolute error (cm⁻¹) |
|---|---|---:|---:|---:|---:|---:|---:|
| Fresh | Triangle | 5 | 4 | 3 | 4 | 4 | 0.776123 |
| Fresh | Three-step vs direct | 46 | 36 | 22 | 33 | 36 | 0.0147615 |
| Fresh | Two equal-length paths | 66 | 46 | 41 | 45 | 46 | 0.008097 |
| Earlier | Triangle | 9 | 5 | 5 | 5 | 5 | 0.002927 |
| Earlier | Three-step vs direct | 147 | 136 | 120 | 134 | 136 | 0.018451 |
| Earlier | Two equal-length paths | 237 | 217 | 199 | 216 | 217 | 0.011462 |

[Fresh results](spectra/fresh.json) · [Earlier results](spectra/previous.json) · [Individual readings and predictions](spectra)

With a prespecified illustrative absolute difference of at least 1 cm⁻¹ between interior role changes and 1× uncertainties, the 46 complete fresh equal-path panels gave 39 shared-only, two ambiguous, one difference-only and four rejecting both. At 4× they gave 40 shared-only and six ambiguous. Removing panels with a repeated wavelength left 26/29 compatible with zero at 1× and 29/29 at 4×. The original assignments beat swapping neighbouring held-out targets within each element in 32/32 pairs, preserving their multiset. The 66 panels have only nine connected groups of exact source strings, possibly fewer independent experiments. Templates overlap. This is a predictive check conditional on the catalogue, without a discovery p-value.

A [repeat candidate](global/repeat.json) selected retrospectively by reported precision is Ne I. The two-path design used 1161.72599, 1141.22575 and 2310.6784 nm and predicted 2396.296122 nm for the masked line, observed at 2396.2964 nm. The signed residual interval at 4× is [−0.006872, 0.007841] cm⁻¹. The conservative guaranteed gap for symmetric bounds must exceed 0.014714 cm⁻¹ at this precision. This proposal requires independent calibration and replication.

## Can one assignment explain every measured line at once?

[Post-pilot plan](Global.md) · [Solver](global_fit.py) · [Full results](global/summary.tsv) · [Certificates](global)

The local comparisons leave much of each spectrum untested. We also used **all** unambiguous categorical pairs with complete observed uncertainties, per element. At 4× the common assignment and the separate assignment both fit He (38), H (97), Ti (4,023) and Cr (4,027). Neither fit Ne (1,595), Na (402) or Fe (9,670). The remaining eight spectra besides carbon supplied no usable intervals for this test. At 1× and 2× only He fit either model on the full inputs. Removing duplicated wavelengths changed H at 1× to separate-only and at 2× to both. That 1× discrepancy itself includes a three-line loop and disappears at 2×. Failures can reflect the imposed simultaneous error bounds, shared systematics, categorical aliases or line assignments. No adjustment for searching many loops supports a significance claim here.

**Carbon was the only full-input separate-only case at 4×.** It did not survive the duplicate-wavelength check. The [follow-up](Carbon.md) tested the shortest contradiction in all 1,380 C I readings. A [dynamic program](carbon.py) minimized the upper bound for closed walks of each exact length from every start. A shortest negative walk has no internal repeat, since a repeated vertex splits off a shorter negative walk on at least one side. No shorter subset can contradict the intervals. The [six-line result](carbon.json) has three positive and three negative coefficients. A common additive meter offset cancels. The discrepancy beyond the envelope is 0.000497 cm⁻¹.

The catalogue uses 4038.1932 ± 0.0007 nm for two transitions with the same start, source and different final J. Leaving both out restores a shared fit. Shortest paths in the remaining graph give a sharp interval for each omitted transition, considered separately. The 4× reported range is [4038.1904, 4038.1960] nm. The other lines allow [4038.181326, 4038.207706] nm for J = 3 but [4038.196811, 4038.214186] nm for J = 4, rounded here to six decimal places. Keeping only the J = 3 assignment therefore restores the fit. This is an outcome-selected diagnostic of a vulnerable input. Neither catalogue assignments nor error bounds can be taken as exact physical facts.

## Reproduction and scope

Run from this directory in a checkout with Lean 4.16.0, Python 3.12 and NumPy 2.3.5. Use an absolute LEAN executable if it is outside PATH. Set DATA_DIR to an absolute cache directory with the 16 exports or omit it for a fresh download. The verifier will fail on catalogue changes. Source URLs and hashes fix the version. The repository includes the selected measurements and per-trial outputs. Full replay requires the original exports.

```sh
nohup sh verify.sh > /tmp/roles-replay.log 2>&1
```

Two clean runs matched [the verification record](verification.log). The script checks the pinned urH-ASA sources, data hashes, all theorem names, warnings and axiom reports, and all generated results byte for byte. The formal proofs use Lean Std. The executable search, data processing, shortest-walk implementation and empirical assumptions are outside the proof kernel. The initial draft needed simplifications in the walk and arithmetic cases. The verification counter was corrected to include results that used no axioms. The catalogue proof also required reducing function applications and handling double negation explicitly.

In the global certificates, sort retained endpoint pairs lexicographically. Arcs 2i and 2i+1 correspond to the forward upper bound and the negated lower bound of pair i, starting from zero. Fitted values index sorted (role, endpoint) pairs, with role 0 for departures and shared states, 1 for separate arrivals. No inferred value of a state is supplied to the selector. The two-contrast search cap and greedy choice of disjoint panels are computational choices. Revisit them for a larger menu or a cost that includes instrument changes. For these finite menus every lower price is separately excluded by an actual common record.

**Goal** — identify the physical origin of state sharing.

**Where I stopped** — the unconstrained additive copy is observationally identical on the accessible labels. The spectra do not supply a calibrated probe between labels.

**Clues toward a solution** — reusing a state in both roles makes a role change testable. The carbon exception depends on assigning one measured wavelength to two endpoints.

**Likely unlock** — independently calibrated and resolved measurements with a competing prediction specified before looking. More spacing statistics cannot break the exact tie.

**Smallest discriminating experiment** — given the remaining C I inputs and their assumed bounds, independently resolve and measure the J = 4 component near 4038.2 nm. A new interval disjoint from the predicted band would reject that particular shared assignment. Recheck the other five lines independently before attributing any residual to the mechanism. Distinguishing the unrestricted continuous copy would still require some new, independently justified restriction on its responses.
