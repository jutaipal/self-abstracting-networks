# The Theory of Almost Everything

[What the first binary distinction buys and what it costs](original_split/README.md) proves the exact error incurred by retaining a single label and compares one, two and three local rules on the same data. [Lean verification](original_split/verification.txt) · [Observational comparison](across_physics/expansion/README.md)

**Start with the [27-task experiment across physics](across_physics/README.md)** and the [cross-domain report](across_physics/Across_Physics.pdf) for the expanded study, then the [spectroscopy report](The_Theory_of_Almost_Everything.pdf) for the finite minimum and impossibility results below.

## A finite version of the question

Given classified transitions X, observed wavenumbers y, a fixed interpreter and an error allowance e, minimise the total length of one code per spectrum subject to an RMS limit. Every parameter, model choice, precision and exception address counts. Graphs and formulas are both data structures in a single interpreter. There is no inference here that two axiomatic foundations are necessary, or that any fixed grammar gives the shortest possible theory.

An oriented transition row of A has +1 for the lower state and −1 for the upper state. A formula predicts a binding potential R/(n−δ)² from assigned quantum numbers, with fixed R and several permitted defect functions. The free graph assigns a potential to every state. The hybrid adds up to 16 greedily selected corrections to a formula, reused on every incident edge. A constant is a separate baseline. A minimal tag and signed block exponent support mantissas of 8, 12, 16, 20, 24 or 32 bits. See [the interpreter](codec_physics.py). All reported errors follow decoding.

## How small is a description of what we saw?

We used 1,591 measured transitions in 11 spectra. The [pooled calculation](frontier.py) allows a larger error in one spectrum in return for lower error elsewhere. Its RMS weights each transition equally. Units are cm⁻¹. These are bytes *conditional on* a common decoder, fixed physical constants, species order, classifications and endpoint table. The separately transmitted [design](results/design.bin) costs 4,905 bytes. The formula and either columns also allow a constant.

| Pooled limit | Formula | Free graph | Either per spectrum | Also allow hybrid | Achieved RMS with full menu |
|---:|---:|---:|---:|---:|---:|
| 1 | Infeasible | 1,814 | 1,706 | 1,356 | 0.993 |
| 10 | Infeasible | 1,393 | 875 | 463 | 9.999 |
| 100 | Infeasible | 1,039 | 188 | 177 | 99.813 |
| 1,000 | 70 | 867 | 70 | 68 | 897.706 |
| 5,000 | 55 | 867 | 55 | 53 | 4,825.237 |

At e = 10 hybrid corrections save 412 of 875 model bytes (47.1%) or 7.1% counting the shared design. At e = 100 they save 11. The [177-byte program](results/pooled100.bin) uses eight formulas and three hybrids. Four spectra individually exceed 100, with Ba II reaching 227.22. Requiring every spectrum's RMS to pass gives [216 bytes](results/theory100.bin), seven formulas, three hybrids and one free graph, with a pooled RMS of 75.36. A pointwise cap is stronger still. [Decoded errors](results/decoded.tsv).

These minima are restricted to combinations of the 5,687 emitted programs. The coefficients came from numerical fitting and the exceptions from greedy search. The pooled frontier uses integer lower and upper bounds on squared error from rational wavelengths and decoded parameters. An independent dynamic program keeps even dominated lengths and recomputes bounds with direct rational subtraction. It verified 17 finite minima and three infeasible cells in the [table](results/frontier.tsv). No bound here excludes a shorter unsearched program or a better vocabulary.

## What will predict an unseen transition?

The [predeclared protocol](PROTOCOL.md) trained the unmodified [H-ASA director](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/san/hasa/director.py) and critic on H I, Li I, Na I, K I and Be II (150 experiences). It then froze the director. Specialist fitting still uses each new species' discovery lines. This is a domain-specific use of the director, with the full menu also materialised for audit. The director never sees validation or test targets for its route. Within the route the shortest validation-qualified packet wins. If validation fails the best validation fallback is scored and flagged. Test cannot restore eligibility.

| Primary e = 100 | Held-out lines | Validation RMS | Test RMS | Pass both |
|---|---:|---:|---:|---|
| Rb I | 41 | 68.42 | 164.36 | No |
| Cs I | 45 | 71.74 | 102.12 | No |
| Mg II | 51 | 27.93 | 20.73 | Yes |
| Ca II | 13 | 118.53 | 37.91 | No |
| Sr II | 28 | 202.53 | 170.70 | No |
| Ba II | 20 | 129.34 | 171.98 | No |

Including rejected fallbacks gives RMS 123.60 over 198 test lines. 152 individual errors were within 100. Only 1/114 eligible predictions lay within the printed wavelength uncertainty interval. The other 84 had no eligible interval, including every Mg II test line. An imposed tolerance and an experimental uncertainty answer separate questions. At limits 1, 10, 100, 1,000 and 5,000, H-ASA passed both gates for 0, 1, 1, 4 and 6 spectra. At 10 the Mg II hybrid cost 76 bytes with 12 corrections, validation 9.84, test 6.97 vs 16.80 for the formula. [Individual query](results/query_mg.json).

- Permuting whole equal-size multiplet blocks within train and validation moved 774 of 778 lines and produced 0/6 passes at 100. Withholding a source component produced 2/5 (Sr II ineligible). Primary lines can share endpoints or experimental origin with training. Classifications can encode knowledge from a complete spectrum. Source blocking and these diagnostics cannot certify complete independence.
- [Sensitivity analysis](STABILITY.md) reused observations in 24 overlapping partitions. At 100 the fixed hybrid passed 66/144, H-ASA 59, full menu 57, formula 39 and graph 3. At 10 the magnesium result recurred on 9/24. This is no demonstration of superior routing.
- [Secondary diagnostic](DIAGNOSTIC.md) on the same data. Minimising validation error in the same routes raised 169 bytes to 333 and reduced test RMS to 109.27 with 2/6 joint passes. Minimising validation error across all families gave 365 bytes, 65.89 RMS and 4/6 passes. This suggests both route choice and selection for brevity matter. The [diagnostic table](results/diagnostic.tsv) preserves every outcome.

## An irreducible residual under a specified law

Any one-energy-per-state model predicts A w. A cycle c with Aᵀc = 0 implies

    ||y − A w||² / m ≥ (cᵀy)² / (m cᵀc)

by Cauchy–Schwarz. The unrestricted real minimum is the squared projection residual per edge. Rounding a root-centred least-squares solution to step h changes every edge by at most h. That change is orthogonal to the projection residual, so a step at most √(e² − floor²) suffices when e exceeds the floor. The [constructive packets](results/witness.tsv) use a separate graph code. Exact integer [cycle witnesses](results/dual.tsv) exclude per-spectrum RMS 1 for Be II, Mg II and Sr II even with arbitrary real node energies. They constrain this measurement table with these assignments. They cannot distinguish rounding, noise, misclassification and missing physics.

## Reproduction and provenance

Use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and optionally ReportLab 4.4.10. From this directory the first two commands decode without source data. Replay uses a temporary directory, rechecks hashes and compares every numerical file. The complete repeat matched, including all 510 predictive decisions and scores. Set a positive e for an individual query. Only the five fixed tolerances were planned.

```bash
nohup python message.py --pooled >pooled.tsv 2>pooled.log
nohup python message.py >each.tsv 2>each.log
nohup bash replay.sh >replay.log 2>&1
nohup env PYTHONPATH="$PWD/deps" python query.py --species Mg --e 10 >mg.json 2>mg.log
```

Sources include the [NIST Atomic Spectra Database](https://doi.org/10.18434/T4W30F), its [lines documentation](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html) and [term series and quantum defects](https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy-term). Observed vacuum wavelengths only, converted with 10⁷/λ in nm. No Ritz targets or tabulated level energies. Inputs and source revision are pinned in [prepare.sh](prepare.sh) and [INPUTS.sha256](INPUTS.sha256).

**Goal** — find compact laws that survive new measurements. **Where I stopped** — the strongest result is a finite minimum on observed data. **Clues toward a solution** — error slack is much more valuable for some spectra than others. **Likely unlock** — calibrate risk across truly new sources and charge reusable shared models. **Smallest discriminating experiment** — freeze the router and the accuracy-first comparator, then test on independently measured spectra at fixed tolerances with published uncertainties.
