# Can two learned rules predict a quantum clock in gravity?

[What changes when the source is in superposition?](source_superposition/README.md) The follow-up tests one-source phase transfer and a conditional two-mass prediction.

1 January 2027 · [Plan](PLAN.md) · [All results](out) · [Contradictory predictions and a separating experiment](CONFLICT.md) · [Previous study](../expansion/README.md)

**Yes, given the rule for composing them.** On three seeded tables H-ASA learned the separate two-level signal and static clock rate. Applying the signal to the elapsed proper time predicted 720 held-out combined signals with maximum error $9.44\times10^{-16}$. The direct H-ASA and SemanticComposer fits both missed. A subsequent small expression search also recovered the composition from joint examples. The experimental summaries admit both the exact and weak-field clock laws.

## Three precise model outputs

Let $x=\Delta E\,t/\hbar$ be the dimensionless phase for coordinate time $t$ and $z=1-2GM/(rc^2)>0$ the supplied Schwarzschild metric coefficient. Measure a balanced two-level state in its initial basis. Twice its return probability minus one gives $Q(x)=\cos x$. A [static clock outside the horizon](https://web.mit.edu/8.962/www/lecnotes/8_962TA-lec-all.pdf) has $G(z)=d\tau/dt=\sqrt z$. Evolution in proper time gives $C(x,z)=Q(xG(z))$. The spacetime is prescribed and classical. This construction tests a specific coupling in a known solution.

[Generation](generate.py) uses complex amplitudes and log/exp at 80 decimal digits, checks the real formulas and writes [50-digit targets](out/signals.tsv.gz). These are calculation digits for exact input coordinates. They imply no such experimental precision. Each of seeds 74101–74103 has 96+96 pure training rows and 256 joint rows. [Split manifest](out/blocks.tsv) separates phases and metric coordinates across sets and across tasks, apart from fixed neutral inputs. Discovery covers phases 0.1–10 and $z$ from 0.25 to 1. Test covers new values in the same range and an extrapolation block with phases 10–16 and $z$ from 0.08 to 0.25. Each joint test block has 20 phases crossed with six metric values. Shared generator and repeated coordinates make these dependent numerical checks.

[Projector and SC comparison](predict.py) uses the [unified API at 65ebd3ce](https://github.com/jutaipal/self-abstracting-networks/tree/65ebd3ce548a2f71b6820e1cf6ae8c5597413342). The H-ASA component is UniversalMathGraphProjector.fit_empirical with 12 implicit iterations. SC uses compose_numeric with phase groups, fp_tolerance 0.05 and the same seed. The pooled fits include role indicators. Internal validation may share coordinates, so the untouched external blocks decide success. All results below are maxima across seeds and both test ranges, with an absolute limit of $10^{-10}$.

| Inputs and target | Worst error |
|---|---:|
| H-ASA separately, Q and G | 0 and $1.11\times10^{-16}$ |
| H-ASA pooled, Q and G | 0.02593 |
| H-ASA directly on C | 2.635 |
| SC directly on C | 2.009 |
| H-ASA pooled, Q, G and C | 11.69 |
| SC pooled, Q, G and C | 2.259 |
| H-ASA on C with elapsed phase supplied | $9.44\times10^{-16}$ |
| SC on C with elapsed phase supplied | 3.265 |
| Frozen Q and G, supplied time substitution, no C training | $9.44\times10^{-16}$ |

Predictions are unclipped. SC given the full composed baseline retained it on all three seeds. [Fits](out/fits.tsv) · [Scores](out/scores.tsv) · [Predictions](out/predictions.tsv.gz). The post hoc [stress grid](out/stress.tsv) finds the finite graph's square root misses tolerance at $z=10^{-6}$ and the joint signal at $10^{-7}$ for $x=10$. The symbolic square root evaluated at high precision remains accurate there.

### What the data identify

The two pure tables alone do not specify a composition. Replacing $G$ inside $C$ by $1+1.01(G-1)$ preserves both pure tables and changes the joint signal by up to 0.110. An eight-option menu selected on 60 joint examples per seed [chose the correct option](out/choices.tsv) in both worlds. The three-bit index presumes that menu. Shuffling phase blocks independently on selection and evaluation and refitting the selector gave zero passes in 999 draws per seed. This is a synthetic sanity check.

After seeing the API results, [enumerate](programs.py) ordered prefix trees through five tokens. Each token costs four bits. Allow the relevant coordinates, one, cosine, sine, square root of absolute value, square, plus, minus and multiplication. Of 4,452 independent joint expressions, only the two operand orders of $\cos(x\sqrt z)$ passed the training limit on each seed. Removing multiplication, shuffling labels or applying the 1% shift yielded no solution in this small language. Allowing calls to learned Q and the already evaluated G changes the [three-output message](out/packets.tsv) from 36 to 32 bits. The decoder, inputs, output order and reference semantics are given. The four-bit saving is reuse of the G expression. The result depends on token prices. It cannot identify a fundamental number of axioms. High-precision decoding agreed with stored test targets within $5.0\times10^{-51}$.

## Experimental checks

[Each source](out/clock_binding.tsv) and [every nonempty subset of six blocks](out/subsets.tsv.gz) were checked with a single rule per channel. The blocks are Q, G, C, clocks, neutron and bursts. [Comparison](out/joint.tsv) uses a conjunction of limits. A pass requires every simulation error within tolerance, every included lab summary within two combined standard errors and every burst prediction inside its own published 99% interval. This is a descriptive compatibility screen without joint confidence coverage. It uses published summaries already seen during design. No fitting or artificial replication of these small samples was used. The APIs operate on the simulated tables. A separate typed evaluator applies the learned symbolic rule to clocks and the supplied physics to the other observations.

- **Four clocks.** The [existing inputs and source links](../expansion/studies.tsv) give observed magnitudes, weak-field reference shifts and errors. Use $z=1+2\delta$ for the ratio of metric coefficients to first order in reference shift $\delta$. For a gradient use its stated length unit. Read the rate from the decoded contrast at phase $\pi/2$ on the monotone branch. Three inputs would round to one in binary64. Both $\sqrt z$ and $(1+z)/2$ pass, with worst residual 0.578 standard errors. The latter fails the synthetic strong-field signal by up to 1.9855. The reference includes gravitational information, so this checks consistency conditional on calibration.
- **Bound neutron.** The [Grenoble result](https://arxiv.org/abs/1902.08775) differs from local gravity by 1.436 standard errors, taking the larger statistical error and combining uncertainties in quadrature. For the ideal linear gravitational potential and hard mirror, compute the Airy-zero gap times $(m_ng^2\hbar^2/2)^{1/3}/h$ using [CODATA](https://physics.nist.gov/cgi-bin/cuu/Value?mn=). [Predictions](out/neutron_diagnostic.tsv) are 462.927 and 647.104 Hz against 464.8 ± 1.3 and 649.8 ± 1.8 Hz. Count the fitted acceleration only. With one common relative adjustment to all five reference magnitudes, the [intersection](out/intersections.tsv) is empty at one standard error and contains zero at 1.5, 2 and 3. This sensitivity check assumes a shared calibration.
- **Four gamma-ray bursts.** [Vasileiou et al.](https://arxiv.org/pdf/1305.3463), equations 3–4 and tables I and III, supply redshifts and calibrated two-sided limits on total dispersion. [Transcription](fermi.tsv) removes factors of 1,000. [Recompute](observations.py) $\tau_n=\beta_n(n+1)\kappa_n/(2H_0 E_{\rm Pl}^n)$ using their central inputs. Here $\beta_n$ is the signed power $(E_{\rm Pl}/E_{\rm QG})^n$. The [integrals](out/dispersion.tsv) differ from printed distances by less than 0.01. Assuming zero intrinsic dispersion, all linear intervals contain zero and jointly allow approximately $[-0.278,0.244]$. Both unit signs fail only for GRB 090510. Omitting it gives $[-5.59,2.21]$. Opposing intrinsic lags of at least 26.6 or 25.4 ms/GeV could move the respective unit predictions to that interval's edge. Quadratic unit effects pass easily. These are alternative analyses of the same events. Source evolution and cosmological uncertainty limit interpretation.

The proper-time model with zero dispersion passed every block. Neither burst dispersion nor the neutron response is derived from the clock. Different observables have different nuisance parameters. Combining their acceptance conditions cannot make them one physical law.

## Replay

Run in this directory. The script fetches only [pinned Python modules](SAN.sha256), verifies hashes, works in a temporary directory and compares every output. For offline use set SAN_SOURCE to the absolute path of a checkout at 65ebd3ce548a2f71b6820e1cf6ae8c5597413342. The offline path reproduced all 26 outputs byte for byte in 20.5 seconds here. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, mpmath 1.3.0, one CPU thread on x86-64. Different library builds can change exact bytes.

~~~bash
nohup bash replay.sh >check.log 2>&1
~~~

[Prediction checks](out/verification.txt) · [Contradiction checks](out/conflict_verification.txt) · [Output hashes](OUTPUTS.sha256)

**Goal** · Test if cross-domain observations require additional physics. **Where I stopped** · Weak-field reference values and propagation limits leave incompatible extrapolations possible. **Clues** · The clock alternatives have the same first derivative at unity. **Likely unlock** · Find a measured regime with demonstrably different predictions after accounting for noise and source timing. **Smallest discriminating experiment** · Before examining another burst, specify an independent bound on intrinsic lag and compare the resulting propagation intervals. For controlled simulations see [the partial echo](CONFLICT.md).
