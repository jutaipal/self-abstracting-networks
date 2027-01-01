# What makes composition predictive?

1 January 2027 · [Plan](PLAN.md) · [Six Lean theorems](Closure.lean) · [Proof dependencies](verification.txt) · [Frozen forecasts](out/forecasts.json) · [Measured errors](out/lines.csv) · [Summary](out/summary.json)

**A shared rule starts to earn support when different routes to the same quantity must agree.** If an untested connection always gets its own freely fitted parameter, apparent success on the observations used for fitting can be automatic.

## A real example

Three assigned transitions of singly ionised mercury have observed air wavelengths of 531.6067, 516.2357 and 449.2831 nm. Trace a path backwards along the first and forwards along the next two. After converting air wavelengths to vacuum, take reciprocals, combine with signs −, +, +, then invert and convert back to air. The missing line is predicted at **438.25467 nm**. The observed value is **438.2549 nm**. Composing the vacuum wavelengths directly gives 433.9121 nm after conversion to air.

This is the established [Ritz combination principle](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html) in a deliberately restricted discovery exercise. We supplied the idea of a single transformed coordinate in which lines are differences. We withheld the choice of coordinate from the numerical selector. The graph of assigned states was given. We did not infer it from raw spectra.

### Where the information comes from

Assume each edge reading after transformation is $w_{ij}=u_j-u_i$. In a connected component, choose a root and one arbitrary origin. Along a tree, every new edge adds one new state and determines its value. **Any readings fit a tree**, for any transform defined on the readings, if the potentials are otherwise free. An additional edge between already connected states now has a fixed value.

[Lean 4.16](Closure.lean) proves this last criterion for integer ticks in a fixed transformed coordinate. Given one exact fit and decidable reachability, every fit agrees on the gap exactly when a path joins the two states, traversing edges in either direction. With disconnected endpoints a translation of one component realises any requested gap. For two fits within e ticks of each observed edge, the endpoint gaps along a k-edge path differ by at most 2ke. The bound is deterministic. It is separate from the uncertainty propagation on real-valued spectroscopic data.

For n states, m measurements and c components, a spanning forest uses n−c edges. The remaining m−n+c independent cycle equations can check the rule. Their measurement errors may be strongly correlated. General composition problems can have other constraints, including known boundary conditions, functional forms and conservation laws. The path criterion is specific to unrestricted potential differences.

Applying this to the [earlier neutron exercise](../README.md), the five early lines contain four distinct edges linking levels 1–5 in a tree. The repeated edge checks consistency. The other Ramsey repeat is predictable from an earlier line. Levels 6, 7 and 8 were absent. Their three new transitions cannot be predicted by this composition rule alone. The supplied Hamiltonian and boundary conditions provided the extra information. This is why an apparently precise prediction does not by itself identify the source of the success.

## Test design and outcome

[Observed values and assignments](data/observations.tsv) come from [NIST ASD, Hg, 400–700 nm, version 5.12](https://physics.nist.gov/cgi-bin/ASD/lines1.pl?A_out=0&J_out=on&allowed_out=1&bibrefs=1&conf_out=on&de=0&en_unit=0&enrg_out=on&forbid_out=1&format=0&intens_out=on&limits_type=0&line_out=0&low_w=400&max_low_enrg=&max_str=&max_upp_enrg=&min_accur=&min_intens=&min_str=&order_out=0&output=0&page_size=15&show_av=2&show_calc_wl=1&show_obs_wl=1&spectra=hg&submit=Retrieve+Data&term_out=on&tsb_value=0&unc_out=1&unit=1&upp_w=700), Kramida, Ralchenko, Reader and NIST ASD Team, [DOI](https://doi.org/10.18434/T4W30F). Of 206 entries, 157 had both an observed wavelength and a level assignment in Hg I or Hg II. Removing six rows at three multiply assigned wavelengths left 88 neutral and 63 singly ionised lines. The two sets have disjoint line reference labels. Configuration, term and J identify each endpoint. No energy, calculated Ritz wavelength, intensity, wavelength-sorted row number, reference or uncertainty is an input to the fitter. Air conversion uses the [Peck and Reeder standard-air dispersion formula](https://refractiveindex.info/?book=air&page=Peck&shelf=other).

* [Preparation](prepare.py) hashes the two identities separately including the ion label. It orders edges by a hash of the seed and ordered endpoint identifiers. Accept an edge into the forest only if its endpoints are still disconnected. Mask all other edges together. The selector sees opaque identities, edge directions and training measurements.
* [Selection](discover.py) compares powers −2, −1, −1/2, 1/2, 1, 2 and log on vacuum wavelength divided by 500 nm. On neutral mercury, the 80 forest edges span 83 levels in 3 components. Eight additional edges select the smallest MAE in air nm. The reciprocal wins at 0.01362 nm. The next best, inverse square root, has 2.206 nm. A nonphysical output or one outside the air conversion range costs 300 nm.
* **Transfer.** With the coordinate fixed, 52 observed lines calibrate 57 new Hg II levels in 5 components. All 11 remaining lines are predicted together. These 11 paths of three edges use 20 distinct calibration lines. A single calibration line appears in up to four paths. This is transfer of the relationship to new states after calibration. It is not an absolute prediction of an unmeasured spectrum.
* **Implementation.** The SC adapter assigns forward and backward traversal to the nested and contrast modes. The signs are supplied. The urHASA writer synthesises the specified powers and their inverses in an exact algebra of exponents using one, products, quotients and square roots. Log and exp are a supplied extra pair. The training-error selector is ordinary numerical code. A separate calculation using a node-edge incidence matrix, a pseudoinverse and direct powers agrees on training and test. No vocabulary search beyond the seven transformations or human–AI comparison was performed.

| Method | Test MAE, nm |
|---|---:|
| Learned coordinate, signed paths | 0.001200 |
| Direct algebra, same selection | 0.001200 |
| Fixed Ritz rule | 0.001200 |
| Add wavelengths in vacuum | 7.6904 |
| Median calibration wavelength | 55.2259 |

Largest absolute error was 0.00277 nm. Six of 11 predictions were within one combined uncertainty, propagated by a first-order perturbation per line assuming independent errors. These diagnostics do not account for shared calibration, blends or level assignment uncertainty. The maximum numerical difference from direct algebra was below 3 × 10⁻¹² nm.

[Alternative forests](out/forests.csv) selected the same coordinate in 100/100 cases. Test MAE ranged from 0.00100 to 0.00244 nm. [Shuffled controls](out/shuffles.csv) use seed 20270102. When the assignments of the neutral lines were destroyed, 81/999 runs still selected the reciprocal but none matched the real training error. With the transfer inputs shuffled separately, 0/999 matched the real test error. These are diagnostics on shared lines, not independent experiments. The prediction file was [committed before scoring](https://github.com/jutaipal/self-abstracting-networks/commit/61a4daed53ee46d91d8302a6ed58cc26ecfe67d0). The analyst knew the physical rule and had access to the catalogue. Most importantly, spectroscopy uses combination principles to assign lines. This conditioning can favour Ritz even with hidden measured wavelengths. The test is a retrospective reconstruction.

## Is a compositional theory of everything sensible?

It is sensible to ask how far observations can be predicted by composing reusable descriptions. Effective field theory already provides a physical precedent for controlled low-energy descriptions, including [gravity](https://arxiv.org/abs/gr-qc/9607039). A unique exact, memoryless projection is more restrictive. Eliminating hidden coordinates can produce [memory and noise](https://www.cambridge.org/core/books/abs/coarse-graining-turbulence/coarsegraining-turbulence-using-the-morizwanzig-formalism/13110CD86230DC2851D5F2B941ACC862).

An unconstrained composition is too permissive to explain the universe. For any law G, attach an arbitrary extra state and update the pair by (G, H). Projecting onto the first component works for every H. The observations on that component cannot identify the hidden law. A useful stronger hypothesis fixes which measurements, uncertainties, interfaces and costs are admissible before seeing the held-out regime. It must constrain new observations and justify its full cost against strong alternatives. The present result recovers a known constraint in atomic physics. It gives no new quantum gravity prediction or evidence about the number of fundamental axiom sets.

A [separate urHASA study](https://github.com/jutaipal/self-abstracting-networks/blob/a967c68cb57e6477624ccd043f3e7403d3379f17/benchmarks/urhasa/discovery/README.md) did find a search-order benefit at a fixed budget on finite expressions. That evidence concerns computational efficiency. It cannot establish a creativity advantage for a scientist with a particular AI.

* **Goal** — Test whether the framework helps discover an unknown relationship.
* **Where I stopped** — Spectral assignments, admissible transformations and the latent-difference hypothesis were supplied.
* **Clue** — A forest fits every transform, while extra measurements can distinguish transforms.
* **Likely unlock** — Use independent assignments or a blinded intervention. Measure a transition by two distinct routes with frozen calibrations.
* **Smallest discriminating experiment** — Randomise access to SC and urHASA before candidate rules are proposed. Balance time and compute, conceal the originating system and ask for a prediction of a new measurement in each of several independent systems. Count abstentions and score after charging for the choice of primitive and observation map.

## Follow-up

[Hidden mercury levels](residuals/README.md) tests whether a failed loop can identify a missing state. Two loops that meet only at that state can distinguish the error from a single bad line under explicit assumptions. In the actual catalogue most mergers could not be localised. The nominal test abstained on every case.

## Reproduce

From the repository root, with Lean 4.16.0, Python 3.12.16, NumPy 2.3.5 and the same project dependencies as the preceding study, run

```sh
nohup bash benchmarks/urhasa/backward_forward/common_present/physics/loops/replay.sh > /tmp/cte-loops.log 2>&1
```

Two replays matched byte for byte. No shared API changed. The [dependency report](verification.txt) has no proof placeholders or Classical.choice. Lean verifies the mathematical criterion. The spectral measurements, the choice of coordinate and the software comparisons are computational checks. Research question by Jussi Taipale. Experiment design, code and analysis by OpenAI Codex (GPT-6).
