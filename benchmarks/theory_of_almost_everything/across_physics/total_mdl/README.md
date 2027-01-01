# How many laws does total description length select?

1 January 2027 · [Protocol](PROTOCOL.md) · [Observations](../expansion/README.md) · [Archive scores](results/summary.tsv) · [Laboratory scores](results/sensitivity.tsv)

**Two is not a stable optimum here.** On 7,621 spectroscopy and gravitation-related values the best two-program archive missed the minimum by 35 bytes. Letting one spectrum program take a variable number of corrections narrowed the gap to one byte. In a separate test of five laboratory summaries, two continuous corrections cost only 0.086 bits more than one when the neutron/clock partition was given. The fixed physical predictions with zero extra corrections beat both. These results concern different observations and different loss functions. Their lengths cannot be added together.

## What would the MDL of quantum matter plus gravity mean?

Use a concrete choice of laws. In natural units consider the bulk action

$$S[g,\psi]=\int d^4 x\sqrt{-g}\left[\frac{R-2\Lambda}{16\pi G}
 +\mathcal L_{\rm SM}(g,\psi;\theta)\right].$$

Quantum mechanics alone does not specify the matter content, particle interactions or even the number of constants. This example uses the minimal Standard Model with massless neutrinos and a classical metric. The conventional count is three gauge couplings, two Higgs coefficients, nine charged fermion Yukawa eigenvalues, four quark mixing parameters and one strong CP angle. This gives 19 plus two gravitational coefficients in fixed units. See [Canetti et al., introduction](https://arxiv.org/pdf/1208.4607) and [Damour, on universal metric coupling](https://www.ihes.fr/~damour/publications/P-08-08.pdf). This deliberately incomplete example already fails to represent neutrino oscillations. Adding neutrino masses, other fields, nonminimal curvature terms or higher orders in an effective field theory changes the count. An overall dimensionful scale can also be exchanged for a unit convention.

[An explicit notation](action.py) lets us price the syntax rather than call it free. A four-byte length and shared preamble use 53 bytes, the matter clause 328, the junction one and the gravity clause 43. [One expression](theory/joined.bin) and [two coupled clauses](theory/split.bin) cost 425 ASCII/framing bytes each. The parser recovers identical clauses because the two possible junctions both sum the sectors. Equal pricing is a control by construction. This is one spelling in a shared language and gives no absolute minimum. The notation supplies the metric signature, integration measure, gauge and matter representations, generation multiplier, kinetic terms, potential, Yukawas, mixing structure and gravity terms. Hypercharges are in units of 1/6. Conventional contractions, covariant derivatives, spin connection, generator normalisation and standard matrix conventions belong to the interpreter. The slots carry names only. A predictive implementation still needs a quantisation prescription for matter, a treatment of backreaction, the state, boundary conditions, renormalisation scheme and scale, observational forward models and noise. No ultraviolet completion or quantisation of gravity has been assumed or tested.

### Continuous parameters and an exact obstruction

Let $B_M$ charge all structure specific to model $M$, including interfaces, prior specification, measurement process and any extra inputs. Hold the rest of the interpreter and experimental design fixed. One legitimate MDL choice is a [Bayes mixture code](https://ir.cwi.nl/pub/15672/15672D.pdf) with a proper joint prior. For a common experimental resolution or noise scale $e$ its score is

$$L_e(M;D) = B_M-\log_2\int p_e(D\mid\theta,M)\,\pi_M(d\theta).$$

For recorded bins use probability masses. For continuous densities report differences under a common reference measure. An exact generic real point does not have a finite lossless code. The integral already accounts for adjustable parameters. Adding a second copy of the fitted real numbers would double charge them. A literal archive sending parameters separately uses a different, two-part code.

**Packaging invariance.** Suppose a function $h$ maps parameters of model 1 to those of model 2, pushing the first prior to the second. Assume $p_e(D\mid\theta,1)=p_e(D\mid h(\theta),2)$ almost everywhere for every relevant $D,e$. Substitution into the integral gives equal predictive distributions. Hence $L_e(2;D)-L_e(1;D)=B_2-B_1$ at every resolution. This also holds when several parameter values map to one. No independence is required. Giving the sectors independent priors when the original prior is correlated changes the model. A real unification could instead predict a previously free constant, restrict a joint response or remove duplicated structure. It earns a shorter code precisely when the data saving exceeds any extra structural charge.

**What the constants tell us.** For the linear Gaussian model $D=J\theta+\epsilon$, $\theta\sim N(0,T)$ and independent $\epsilon\sim N(0,e^2\Sigma)$, set $A=\Sigma^{-1/2}JT^{1/2}$. Subtracting the conditional Gaussian entropy from the marginal entropy yields the expected information about the parameters, in bits,

$$I_e=\tfrac12\log_2\det(I+A^\top A/e^2)=\tfrac12\sum_{j=1}^{r}\log_2(1+s_j^2/e^2),$$

where $s_j$ are the nonzero singular values and $r$ is the rank. This determinant is the precision term in the integrated code. The realised fit term still matters. A nonlinear model needs the actual integral or a justified local approximation. Each term increases by at most one bit when $e$ halves, since $(1+4u)/(1+u)\le4$ for $u\ge0$. Thus

$$0\le I_{e/2}-I_e\le r\le d.$$

As resolution improves the increment approaches $r$. For 21 independent unit responses with unit prior variance and noise 0.1, the example gives 63.253 + 6.658 = 69.911 bits. Halving the noise adds 20.887 bits. A check with 21 correlated parameters, nine observations and a rotated basis instead approaches nine. This is information about identifiable directions. It says nothing by itself about how many groups we should put them into.

For a worst-case tolerance without a noise model, take independent continuous response intervals of widths $W_j>0$ and maximum absolute error $e>0$. The exact covering number for the full box is $\prod_j\lceil W_j/(2e)\rceil$. Subdivide each axis for the upper bound. For the lower bound place that many points on each axis spaced strictly more than $2e$ apart when there is more than one point. Their Cartesian product requires distinct boxes of radius $e$. The ceiling of the base-two logarithm gives a fixed-width index cost. The constants can be continuous throughout. A relation can shrink the attainable set and reduce this cost. Merely regrouping coordinates leaves the cover unchanged.

**A test for a proposed unification.** Suppose an independent parameter previously ranged over an interval of width $W$ in directly observed units. A new relation determines it from the remaining observations within the same error budget. Under the box code, removing this coordinate saves $\log_2\lceil W/(2e)\rceil$ ideal bits, provided it introduces no additional uncertainty elsewhere. An extra $b$-bit law breaks even when this saving covers $b$ and any extra residual or interface costs. For example, reducing two independent unit-width responses to one exact diagonal at $e=1/200$ changes the cover from 10,000 possibilities to 100. Fixed-width indices fall from 14 to 7 bits. This saving comes from a prediction. Calling the original square one theory has no effect on its 10,000 possibilities.

**Scale check on measured quantities.** Use the [2022 CODATA recommended values](https://physics.nist.gov/cuu/pdf/wall_2022.pdf) individually, approximating log measurement error by fractional standard uncertainty and choosing a Gaussian prior of standard deviation one on the natural log of each quantity in fixed units. The illustrative precision costs are 15.44 bits for $G$, 32.63 for $\alpha$ and 39.73 for $R_\infty$. These are different sensitivities to measurement, conditional on the chosen widths. CODATA values are adjusted estimates with dependencies, and the Rydberg constant is derived. Do not sum the three or extrapolate the result to all constants. [Calculation and numerical invariance checks](theory/action.json).

## How the meaning of error changes the result

Use one [measured response divided by its reference](../expansion/studies.tsv) from each of the Grenoble neutron, Boulder, JILA, Wisconsin and Tokyo clock investigations, in that order. The reference values already use quantum and gravitational physics. We can ask whether the measurements justify additional responses $1+\delta_b$ varying by block $b$. We cannot identify all 21 constants from these summaries. The strongest clock datum dominates, and laboratory and probe type are confounded for the only neutron point. We use the earlier [uncertainty propagation](../expansion/lab.py), treating quoted components as independent even for systematics.

**Hard limits.** Intersect intervals $[y_i-e\sigma_i,y_i+e\sigma_i]$ within each block for ratios $y_i$. The smallest feasible $e$ is 1.43613 with $\delta=0$, 1.40313 with one shared correction and 0.57750 for separate neutron and clock corrections. At one standard error the prespecified split fits and the shared value fails. The same pattern occurs in 9,832 of 100,000 null draws from independent Gaussian errors about the fixed predictions. The common minimum tolerance is at least as large as observed in 49.723% of draws. A feasible split alone is weak evidence.

For an explicit distribution with bounded errors we also give the errors independent uniform densities on those intervals relative to the predictions. Integrate the prior over each feasible intersection. Common normalisations cancel at a given $e$. A singleton intersection has zero mass for a continuous prior. At $e=1$ with a 1% Gaussian prior width the prespecified split costs 8.9357 bits excluding the shared density normalisation. Searching over labelled observations with the partition code below selects five blocks at the same displayed precision because the five-singleton partition needs no membership information and three clock constraints are broad. At $e=1.43$ one correction wins and at $e=1.44$ the fixed rule wins. The [hard scores](theory/hard_summary.tsv) were added after the primary test. [Full grid](theory/hard.tsv) · [Null draws summary](theory/hard_null.json).

**Gaussian errors.** Put independent $N(0,\tau^2)$ priors on offsets, primarily $\tau=0.01$. Use the quoted standard errors. For $x_i=y_i-1$, $w_i=1/\sigma_i^2$, $u_b=\sum_{i\in b}w_i$ and $v_b=\sum_{i\in b}w_i x_i$, completing the square gives the length relative to offset zero

$$\Delta_b=\tfrac12\log_2(1+\tau^2 u_b)-\frac{v_b^2}{2\ln(2)(\tau^{-2}+u_b)}.$$

Use equal probability for zero through five blocks, cancelling the common $\log_2 6$. For each positive count use a uniform prior among partitions with that count. There are 1, 15, 25, 10 and 1 respectively. We enumerated all 52 nonempty partitions and also marginalised within each count. We checked by sequential prediction and direct covariance integration.

| Additional calibration | Relative bits | Membership assumption |
|---|---:|---|
| No correction | 0 | Fixed prediction |
| One common correction | +6.7451 | One partition |
| Neutron and clock corrections | +6.8315 | Family labels prescribed |
| Best pair of groups after search | +10.6524 | Includes $\log_2 15$ |
| Mixture over all two-block partitions | +6.7900 | Average probabilities |
| Separate correction per study | +6.8339 | One partition |

The searched two-block winner isolates Boulder and groups Grenoble with the three remaining clocks. The fixed response wins across all 15 prior/noise settings. In [100,000 null simulations](results/null.json) at the main settings the fixed response won 99,689 times, one block 165 times and five blocks 146 times. Injecting a two-percentage-point offset into the neutron study made five blocks win 86,670 times and the fixed response win the other 13,330. This negative control for interpreting counts shows that even a known single discrepancy can yield an apparently elaborate partition. The Gaussian and uniform comparisons use different observation models. A Gaussian model allows measurements beyond a hard cutoff.

## What the H-ASA run measured

The [42-table snapshot](../expansion/README.md) contains 12,663 target values. The spectroscopy and gravity comparison combines 24 observed spectra and five other tables (SPARC, Pantheon, Planck and two white dwarf samples). Calling them gravitational labels their subject. It does not establish that they isolate gravity. Astrophysical parameters, survey selection, cosmological assumptions and supplied quantum state assignments matter.

We minimise a physical byte stream given the same [69,332 bytes of design information](../expansion/results/design.bin) and fixed interpreter for all comparisons, even for a subset. Here $e=0.1$ means a maximum absolute reconstruction error of 0.1 times each table's discovery-set standard deviation (seed 90311). It is unrelated to one laboratory standard error. All archive fitting and model selection see the targets. These are compression results. The earlier [separate prediction test](../expansion/README.md) remains the relevant assessment of transfer.

| Data and candidate language | Direct | One | Two | Fewest bytes | Optimal program counts |
|---|---:|---:|---:|---:|---:|
| 42 tables, H-ASA | 4,564 | 4,304 | 4,233 | 4,044 | 14–15 |
| 42, H-ASA with extra physical terms | 4,564 | 3,900 | 3,640 | 3,399 | 12–14 |
| 29 spectroscopy and gravity, H-ASA | 2,905 | 2,834 | 2,812 | 2,782 | 8 |
| Same 29 with extra physical terms | 2,905 | 2,241 | 2,170 | 2,135 | 6 |
| Same 29 with flexible spectral order | 2,905 | 2,186 | 2,115 | 2,114 | 3 |
| Same, explicit byte per spectral order | 2,905 | 2,210 | 2,139 | 2,138 | 3 |
| 24 spectra with extra physical terms | 1,695 | 1,031 | 1,016 | 997 | 4 |
| Five gravity-related tables with extra terms | 1,212 | 1,141 | 1,140 | 1,140 | 2 |

The [fixed-order archive](results/joint.bin) needs 379 bytes for framing and scales, 68 for its six structures, four for a shared Rydberg value, 154 for 77 fitted coefficients and 1,530 for correction streams and flags. Four structures differ by the number of orbital corrections. The [flexible archive](results/packed.bin) needs 379 + 49 + 4 + 152 + 1,530 bytes. Its 76 coefficients are local, largely phenomenological fits. They are unrelated to the 21 fundamental slots of the illustrative action above.

In the flexible comparison, two structures cover the spectra and the Pantheon supernova measurements. The third covers SPARC galaxy rotation curves. That 11-term program saves 24 bytes locally after its coefficients and residuals, then costs 23 bytes to describe. It disappears as a strict advantage at one more byte of cost. Planck and both white dwarf tables take the direct correction route. The pair on the gravity subset alone comprises two empirical formulae for two different surveys. No candidate in the experiment solves the field equations of quantum gravity.

### Ablations and controls

- The 42-task full comparison and sensitivity subsets were planned in the [protocol](PROTOCOL.md). The combined 29-task view, the two flexible formats, the explicit action spelling and the uniform-error likelihood are follow-ups. Their interpretation is exploratory.
- With extra terms on the 29 tasks, $e=0.03$ selects five programs, $0.10$ selects six and $0.30$ selects nine to ten. Increasing the term identifier from two bytes to four gives four to five at the primary tolerance. Requiring every fitted coefficient to be binary32 gives four. A change in the decoder can matter as much as a change in precision.
- Opening every proposal path with added physics gives the same minimum on the 29 tasks. On all 42 it saves two bytes over the H-ASA route (3,397 versus 3,399). Removing the ten director-development tasks leaves ten programs and 2,954 bytes for H-ASA with external terms. There is no demonstrated advantage to director routing on this storage endpoint.
- A grouped sign control about the discovery mean (seed 114011 plus task index, CMS in blocks of 12) on the 29 tables selects exactly two programs, the supplied leading spectral term and an intercept. It uses 3,578 versus 3,631 direct bytes. Sign flips preserve some structure and scales. One diagnostic cannot establish a pure-noise false discovery rate. A preferred count of two can survive the destruction of much of the original signal.
- In the earlier format all 42 direct targets used 4,562 bytes, the frozen routed option 4,305 and a separate supplied ion-family recoding 3,913. The new framing costs two more direct bytes. The new 3,399-byte result benefits from the broader external terms, coefficient precision and sharing. The absolute size including the shared design is 72,731 bytes for that case. A new interpreter would also have to earn its implementation cost if the decoder were not shared.

### Optimisation and scope

1. [Generate candidates](emit.py). Rebuild both frozen H-ASA directors from ten development tasks (seeds 88601–88606), checking the original logs and both heads byte for byte. The coding director selects a formula, graph, hybrid or stop route. Allow an intercept and direct fallback. The unrestricted comparison also permits generic paths. Even the base dictionary supplies physics features and graph algorithms. The extra candidates add a Rydberg term with 0–4 fitted orbital corrections, a cold white dwarf mass-radius formula and a corresponding redshift formula. These are supplied scientific knowledge. No discovery of these primitives is claimed.
2. Continue each original 20-step greedy path while extra terms could still fit within the direct payload, subject to sample size, available features and numerical stopping. The cheapest fitted scalar is two bytes. At the primary tolerance the 42 real tables yielded 5,722 candidate/precision trials, 2,149 on extended paths and 995 retained locally improving entries. The [real](results/menu.json.gz) and [sign control](results/null_menu.json.gz) gzip JSON-lines files contain routes, scales, counts, direct streams and every retained candidate with encoded coefficients and corrections. Dominated trials are reproducible from the generator.
3. [Minimise total bytes](select_mdl.py). Charge every distinct ordered list of terms once and each used literal once. Charge every table's coefficients and corrections separately. The unit of counting is a transmitted prediction template. A graph coordinate or a formula uses the task's supplied inputs. An integer program decides which templates appear and permits each task at most one, with direct coding available at all times. No per-program byte budget or externally fixed number of templates enters the minimum. Direct ties are discarded before counting. Opposite tie breaks find the smallest and largest counts at the same optimal byte length. One byte outweighs all tie breaks. We require zero solver gap and reconcile the result against the physical bytes. Global optimality is conditional on the retained proposals and format. Greedy paths, least squares, finite precision choices, the allowed instructions and the absence of arbitrary compositions limit the search.
4. [Encode and decode](wire.py). Two bytes carry mode and count. Programs use a variable-length term count and two-byte symbol indices, or four in the wide test. Charge named physical constants once as binary32 if used. Each table carries a one-byte route, four-byte length and binary64 step, plus one flag byte counted in the residual length. In flexible mode reserved route values carry the orbital prefix length or a separate byte pays it explicitly. Each local coefficient vector uses binary16 or binary32. The residual step is $1.99999 e$ times the discovery standard deviation. Compare integer, differenced, optionally zlib-compressed and nearest-preceding-input graph streams. A decoder needs the design and interpreter but no response table or director.
5. [Audit](audit.py). Decode each [stored packet](results/packets.json.gz) against the original measurements or the seeded control. All 433,594 values across 44 encodings, including repetitions and controls, meet their limits. Independently enumerate singleton and pair optima on 22 profiles after the same dominance filtering. See [checks](results/verification.txt), [maximum errors](results/verified.tsv), [assignments](results/assignments.tsv) and [count profiles](results/frontier.tsv). Profiles include counts through at least one past the largest optimum when feasible.

### Reproduction

Run in this folder on the research branch. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and zlib runtime 1.4 were used, one numerical thread. The script checks two pinned SAN dependencies, downloading them if absent. The default reuses the retained candidates. The raw mode regenerates them from the archived measurements. To check extraction from the original public sources see the [previous study](../expansion/README.md). Library and linear algebra versions can affect byte comparisons.

~~~bash
nohup bash replay.sh >snapshot.log 2>&1
nohup bash replay.sh raw >raw.log 2>&1
nohup env PYTHONPATH="$PWD/..:$PWD/../expansion:$PWD/../.." python3 wire.py results/packed.bin >decoded.tsv 2>decode.log
~~~

Both modes reproduced every stored result byte for byte. During development a raw replay was interrupted by a shell syntax error when the script was edited during execution. The completed rerun used the final unchanged script. A standalone decode also returned 7,621 targets.

### What would settle more?

- **Goal** — Compare independently predictive matter and gravity theories on common physical observations while charging every extra measurement assumption.
- **Where I stopped** — The interpreter fits empirical tables. The laboratory comparison takes the two physical response equations as inputs. Neither starts with candidate microscopic dynamics and computes all observed data. The shortest complete theory remains unknown.
- **Clues toward a solution** — The one-byte advantage of the SPARC program, sensitivity to spectral order and the simulated calibration discrepancy all argue against interpreting program counts literally. Equality of joint prior predictions gives a rigorous test for a pure relabelling.
- **Likely unlock** — Specify rival forward models that impose different measurable relations among constants, a common state and noise model, and a shared language whose extra instructions are charged. Discard the present proxy as soon as those models can predict matched observables.
- **Smallest discriminating experiment** — Freeze a quantitative relation that predicts a response in a new laboratory from other measurements, with its allowable uncertainty and fallback cost. Score that response blind against a model with a separate local coefficient, then repeat with a second instrument to break the laboratory/probe confound. No observation can separate models with identical prior predictive distributions.
