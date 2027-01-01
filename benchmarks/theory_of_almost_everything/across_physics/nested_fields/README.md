# Compressing nested fields and the self

1 January 2027 · [Exploratory plan](PLAN.md) · [First physics comparison](../total_mdl/README.md) · [Lean proofs](Nested.lean) · [Checks](out/verification.txt)

**The data can justify extra structure without identifying a unique number of axiom systems.** In our physics example, listing the actions separately in one message ties adding them into a single expression. In a separate clinical example, one shared update rule with individual memory ties two clinic-specific rules at 339 bits for 444 binary follow-ups under one explicit prefix code. One bit of pricing changes the winning set. Both are comparisons in finite languages.

## Nested predictions

Fix what the receiver already knows, a target, an error criterion and a language. For an ordered path through nested fields a possible code length is

$$L(B)+\sum_j [L(M_j,I_j\mid B,M_{<j})+L(D_j\mid B,M_{\le j},I_{\le j},D_{<j})].$$

Here $B$ carries the shared background, $M$ the extra models or memory updates and $I$ the interfaces. Each observation is paid for once. If the lower-level observations are given by the question, condition on them. If only a high-level prediction is needed, the low-level simulation is optional and must earn its cost. Merely copying parent information into each field can inflate the apparent reward for unification. Conversely, silently supplying the genome, environment, patient record or a simulator makes a high-level description deceptively short.

For independent choices with no ties and the same downstream alternatives, one root plus the number of local modules whose **complete** costs beat inline coding is optimal. If a new module costs $s$, and each use costs $a$ for reference and $r$ for remaining errors against a literal cost $c$, install it when $s+n(a+r)<nc$. More generally, a locally expensive choice may enable savings further down. [Nested.lean](Nested.lean) computes least cost recursively, retaining all counts on tied branches. The theorem **optimal_iff** proves that membership in the resulting count set is equivalent to attaining the global minimum among the feasible descriptions. **independent_count** proves the simpler rule. No per-module cap appears. The tree represents the given feasible candidates, including any sharing decisions. It cannot establish that a search proposed every possible theory. The example **any_optimal_count** changes the menu deliberately. It demonstrates underdetermination by the objective alone.

There are two meanings of self-compression.

- A model of a continuing system may reuse a seed, update rule and old observations. At time $t$ it can use only information that the decoder already has. A program that receives its own answer as input has not communicated that answer. Exact reconstruction from messages makes the encoder injective.
- When the complete state of an autonomous deterministic system returns, so does the future. Equal measured states do not guarantee this. If the acceptable next outcomes of two hidden states are disjoint, no predictor seeing only the common projection can satisfy both. The proof applies equally to overlapping-looking cycles with different latent damage. A periodic string can also have an arbitrarily complicated first period. The compression arises from the part that can be reused.

The twelve finite theorems compile in Lean 4.16.0 without admitted statements or Classical.choice. They concern code accounting and dynamical implications. The physical notation and numerical data are audited separately in Python.

## A concrete budget for unification

The question priced here is how to send the [existing action text](../total_mdl/action.py) and numerical inputs to an interpreter that understands conventional field notation. Each standalone description includes the shared preamble. One combined message includes it once. Results are in bits, including all format selectors.

| Target | Structure | Input values | Total |
|---|---:|---:|---:|
| [Minimal Standard Model](out/SM.bits) | 2,189 | 447 | 2,636 |
| [Classical GR with cosmological term](out/GR.bits) | 661 | 61 | 722 |
| Two standalone records | 2,850 | 508 | 3,358 |
| [Two sectors, common preamble](out/split.bits) | 2,421 | 508 | 2,929 |
| [One expression](out/joined.bits) | 2,421 | 508 | 2,929 |
| [Matter with a neutrino extension](out/SM_nu.bits) | 2,437 | 546 | 2,983 |
| [Extended matter plus gravity](out/joined_nu.bits) | 2,677 | 607 | 3,284 |

**Decision rule.** Under this accounting a replacement with structure $S$, remaining parameter cost $P$, extra interface charge $J$ and change in residual cost $\Delta R$ improves the minimal joint description precisely when $S+P+J+\Delta R<2929$. The corresponding extended benchmark is 3,284. There is no estimate here of the costs of observables that either model cannot reproduce.

- The first 429 bits are already saved just by sharing the preamble, framing and compression context. The plus sign does nothing more than the separator. Credit neither saving to discovery of new physics.
- With the old action structure fixed, predicting all the minimal inputs frees at most 508 bits in the literal value code, or 607 in the extension. Predicting just the two gravity values frees 61. A new rule must also pay to identify the derived slots, its constants, the inference method and any residuals. A margin of zero ties. If only the old matter record must remain intact and the entire gravity addition can be replaced, the incremental allowance relative to the minimal combined baseline is 2,929 − 2,636 = **293 bits**. Under the extension this becomes 301 bits.
- Predicting a few values frees only their conditional cost. For example the literal fields for the fine structure constant and electron mass take 48 and 50 bits. The numerical precision terms alone are about 32.63 and 31.57 bits in the scale model below. A cheap way to compress arbitrary numbers can lower these budgets without discovering any physical relation.

### Exactly what was counted

[physics.py](physics.py) compares two lossless encodings of each fixed action string, seven-bit ASCII or raw DEFLATE at level nine, crossed with binary and decimal scientific notation. Charge two bits for the target, one for compression and one for radix. An Elias gamma count precedes the text. The fixed decoder specifies the conventional input basis and order. Each exact zero costs one bit. A nonzero has a presence bit and sign, a signed gamma exponent, a gamma digit count and a fixed-width rank within the normalised significands. Choose the first resolution with half-step within the quoted width, then round. Every reconstruction is checked with rational arithmetic. Files ending in .bits are printable bit strings. Their transport newline has no payload. See [all format costs](out/formats.tsv) and [actual decoded inputs](out/parameter_costs.tsv). Values fit the specified marginal widths simultaneously. This is neither a simultaneous confidence region nor a guarantee on resulting predictions.

The totals are minima over these particular formats and upper bounds on description lengths in a language that includes them. Changing units, parameter basis, interpreter, representation of a number or allowed mathematical primitives can change them. A much shorter spelling could exist. The strings specify bulk actions in a conventional interpreter. They do not implement a solver, quantise gravity, specify initial or boundary conditions, describe everything observed in the Universe, or include a likelihood for all physics. The mapping from a conventional measured input basis to renormalised couplings, unit conversions, measurement conventions, standard gauge and spinor calculus and the number codecs are shared background. A theory requiring a new dictionary must pay for that dictionary. This distinction prevents interpreting 2,929 as an absolute MDL.

**Inputs.** The [2026 Particle Data Group tables](https://pdg.lbl.gov/2026/tables/contents_tables.html) supply the [transcribed values](pdg.tsv). Use the [19 + 2 convention](https://arxiv.org/pdf/1208.4607) for comparison with the earlier work. The independent input coordinates, not their statistical independence, are intended here.

- [Physical constants](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-phys-constants.pdf) give the low-energy fine structure constant, Fermi constant, Z mass, strong coupling at the Z mass and $G$. The [gauge/Higgs table](https://pdg.lbl.gov/2026/tables/rpp2026-sum-gauge-higgs-bosons.pdf) supplies the Higgs mass. We omit redundant predictions such as the W mass.
- [Leptons](https://pdg.lbl.gov/2026/tables/rpp2026-sum-leptons.pdf) and [quarks](https://pdg.lbl.gov/2026/tables/rpp2026-sum-quarks.pdf) supply nine masses in GeV. Use the quoted running masses at 2 GeV for u,d,s and at their own scale for c,b. Use the top pole estimate from cross sections. Keep the printed 90% widths for the five running masses. For the [CKM fit, Eq. 12.26](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-ckm-matrix.pdf), take the narrower of asymmetric errors. Converting only the five 90% widths to approximate one-sigma values raises the minimal joint length to 2,944 bits.
- [Strong CP](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-axions.pdf) is bounded at roughly $10^{-10}$. A zero value is a compatible representative. There is no determination of exact zero. Describing this point in a code with a zero symbol costs one bit. The event of falling in that interval under a continuous uniform angle on $[-\pi,\pi]$ would have a surprise of 34.87 bits. This answers a different question. Never add both charges.
- Infer $\Lambda=3\Omega_\Lambda H_0^2/c^2$ from [PDG Table 25.1](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-cosmological-parameters.pdf), first column. Use $h=0.674\pm0.005$ and $\Omega_\Lambda=0.685\pm0.007$, giving $1.091\times10^{-52}$ per square metre. Use an upper envelope of first-order propagated widths over the unknown correlation, about 2.51% relative. See [sensitivity](out/precision.tsv) for different correlations and the second column. This is model-dependent. Flat ΛCDM, a fixed neutrino mass sum of 0.06 eV and several fitted cosmological parameters underlie the inference. This is a scale estimate imported from that fit, not a joint refit with massless neutrinos.
- [Oscillation sensitivity](oscillations.py) adds three right-handed singlets and Dirac mixing, imposes normal ordering and zero lightest mass, and uses the [six inputs](out/neutrinos.tsv) on pp. 10–11 of the lepton table. The two squared-mass differences imply an approximate sum of 0.05893 eV. The lightest mass and ordering are assumptions, and the phase is poorly determined. Other neutrino models would have different prices. [The two layouts still tie](out/extended.tsv).

**Continuous cross-check.** In the earlier local independent Gaussian approximation for logarithmic inputs, the precision component is $\frac12\sum_i\log_2(1+(\tau x_i/w_i)^2)$ for nonzero estimates $x_i$ with width $w_i$. With $\tau=1$ the 18 nonzero matter estimates give 225.26 bits, gravity 20.76, total **246.02 bits**. Varying the prior width from 0.1 to 10 changes the total from 179.98 to 312.45. This calculation approximates printed widths as noise scales and omits covariance, including the dependence of adjusted constants. It is an expected precision term, not a separate charge or a basis-free upper bound. The full [continuous derivation](../total_mdl/README.md) applies to a specified joint prior and observation model. No granularity of nature is assumed.

## Biology and medicine as nested predictive tasks

A useful restriction of biology could be the set of trajectories that maintain selected functions despite perturbation. A model of repair then predicts which trajectories regain those functions, how soon and for how long. A system may maintain function without repeating a full state. An unhealthy process may recur very regularly. A clinical objective has to specify what matters beyond survival, including function or participation as in the [WHO framework](https://www.who.int/classifications/international-classification-of-functioning-disability-and-health). These endpoints and their values cannot be read from codelength. See also [The biology of physiological health](https://pmc.ncbi.nlm.nih.gov/articles/PMC7409982/).

The scope of all chemistry is formidable, but chemical systems can also be [oscillatory](https://www.scholarpedia.org/article/Belousov-Zhabotinsky_reaction) and noncyclic relationships such as [water vapour pressure in a temperature range](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=4&Type=ANTOINE) can have short effective descriptions. Restrict the prediction problem first. How many configurations a field permits does not determine how many bits its rules require. A biological test might be easier because viable states are restricted or harder because of hidden history.

### Two prospective scoring exercises on archived data

The [initial comparisons](longitudinal.py) use a fixed training set, a shared model family and ideal predictive log lengths. No causal or therapeutic conclusions follow. The datasets are small public examples. See [losses](out/prediction.tsv), [diagnostics](out/test.json) and [randomisations](out/permutations.tsv). The raw data come from the pinned [Rdatasets revision](https://github.com/vincentarelbundock/Rdatasets/tree/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae) and are checked against SHA-256 values in the reader. Row numbers are excluded from all features.

**A daily cycle.** [RepeatedPulse](https://www.rdocumentation.org/packages/Stat2Data/versions/2.0.0/topics/RepeatedPulse) contains four readings on each of 26 days from one student. Fit on the first 13 days and score the next 52 integer measurements. Use Gaussian bin probabilities with a fitted residual deviation per model, floored at half a unit. Pooled mean costs 174.10 bits, separate means by clock slot 175.54 and the preceding day's same-slot value 187.29. No gain from phase here. Randomly rotate the four slots within each day, preserving that day's values and cyclic ordering, then refit. This assumes exchangeability of the phase origin under the null despite unequal spacing. Holm-adjusted $p=0.868$. A single participant cannot rule out physiological rhythms.

**Repeated respiratory status.** [Trial documentation](https://rdrr.io/cran/geepack/man/respiratory.html) describes 111 people at two clinics with baseline and four binary follow-ups. Subjects are identified by clinic and local ID. IDs repeat across clinics. We checked uniqueness of each visit and consistency of baseline, arm, sex and age. The source supplies no global linkage key to audit unreported cross-enrolment. Fit cell rates on the other clinic with half-count smoothing. At each visit predict using only earlier states and any permitted assignment information. Flipping every current and future outcome does not change the corresponding predictions. Swapping clinics is a transport check, not an additional independent trial.

| Test clinic | Outcomes | Pooled bits | Previous status | Previous status plus arm | Own running frequency |
|---|---:|---:|---:|---:|---:|
| 1 | 224 | 251.89 | 184.34 | 188.36 | 159.97 |
| 2 | 220 | 230.52 | 174.12 | 171.99 | 173.58 |

Arm information added 4.03 bits of loss in clinic 1 and saved 2.13 bits in clinic 2 relative to previous status. Permute the entire arm label per person within clinics, refitting each time. Adjusted one-sided $p$ values are 0.868 and 0.126. The three prespecified comparisons share a Holm correction over 1,999 randomisations each with seed 777101 and the plus-one convention. These tests estimate the utility of a feature under particular predictors. They do not test the absence of a treatment effect.

### Can one rule compress many selves?

The [additional lossless experiment](self_code.py) sends every follow-up bit given trial arm, clinic, baseline and visit boundaries. Use an equal three-bit index over eight rules. Each estimated binary context starts with half a success and half a failure, and updates from decoded observations. The personal rule after $s$ previous good outcomes in $n$ observations uses

$$P(Y_{n+1}=1\mid s,n)=(s+1/2)/(n+1).$$

Both sides update the same two counts. No parameter vector or observed trajectory is secretly supplied for a new person. One variant includes baseline in the counts, another excludes it. The other candidates use raw bits or shared rates by pooled status, arm, baseline, previous status, or previous status with arm. A rational arithmetic encoder emits the shortest dyadic interval contained in the message interval. Decoding has no access to the follow-ups. An independent beta integral checks the pooled and personal lengths.

[Results by clinic](out/self.tsv) show an important distinction between identity and useful weighting. Counting the matching baseline reduces ideal length by 22.20 bits in clinic 1 but increases it by 4.51 in clinic 2. Giving the true baseline beats randomly reassigning it within clinic and arm in both cases, adjusted $p=0.001$ and $0.013$ in this exploratory two-test family. The [control](out/linkage.tsv) preserves all four follow-ups together, with [1,999 permutations](out/linkage_null.tsv) and seed 777102. Baseline carries information even where giving it a full vote hurts. Reversing the follow-ups leaves the personal frequency code unchanged. It captures persistent differences between people without having to learn any cycle or direction of recovery.

[Full layout search](layouts.py) checks all 80 choices under three prefix codes. All 240 packets reconstruct every status exactly. There is one globally fitted rule, one rule whose context counts reset at clinic boundaries, or two selected rules. With one bit for a global rule layout and two for either other layout, the best lengths are respectively **339, 341 and 339 bits**. The best single rule uses each person's own history, including baseline. The best split uses that same rule in clinic 1 and either previous status plus arm or individual history without baseline in clinic 2. With two bits per layout the split wins by one bit. [All lengths](out/layouts.tsv) include the ideal values, for which rounding also matters. A raw stream without any selection costs 444 bits. All choices of starting language remain conditional on the shared observations and algorithm. These exploratory comparisons cannot identify an optimal number of axioms of medicine.

## Reproduction and limits

Use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, zlib runtime 1.4 and Lean 4.16.0. From this folder run

~~~bash
nohup bash replay.sh >replay.log 2>&1
~~~

The script fetches two pinned public CSVs if absent and checks both before scoring. The repo retains aggregate results, exact bitstream hashes for the individual clinic encodings and randomisation scores. It does not re-publish individual clinical rows. The local run used the same pinned files obtained through GitHub and reproduced all stored outputs in a temporary folder. Initial development caught an incorrect split at a vertical bar inside an absolute value in the action text. The parser now uses the final separator and verifies the two sources agree when it is replaced.

- **Goal** — Measure the incremental predictive information required from a parent field to a child field, including the cost of representing a continuing individual.
- **Where I stopped** — No complete physical forward model has been supplied for these individuals. There is no matched record here of an entire organism, hidden damage, perturbation, recovery and higher-level function. The independent experiments cannot be summed into an MDL for the universe or a patient.
- **Clues toward a solution** — A shared program with local memory can explain between-person persistence. Its invariance to time reversal makes it a useful control against mistaking heterogeneity for repair. The two clinics disagree about how strongly baseline should count.
- **Likely unlock** — A longitudinal data set with repeated disturbances, measured function, external timing and independent people and sites. Compare a hierarchy of latent-state updates with fixed person-specific propensities, clock phase and a flat predictor at the same information access. Keep clinical utility separate from predictive accuracy.
- **Smallest discriminating experiment** — Freeze a prediction of time and quality of return after a recorded disturbance. Test on an unseen site, then reverse the order of the trajectory within each individual while preserving the observations. Require improvement over the order-invariant personal code on true forward trajectories and replication in another cohort. A loss of accuracy after reversal can also arise from drift, so match calendar time and follow-up before attributing it to recovery.
