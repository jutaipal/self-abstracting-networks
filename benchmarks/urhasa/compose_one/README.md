# What can a single example identify?

**An exact integer answer uniquely determined an unseen three-input operation in 14,548 of 23,040 random trials (63.1%). Choosing one input before seeing the answer raised this to 21,454 (93.1%). A single yes/no answer never sufficed.** The learner had six equally likely source operations and no hints about which to use. Red Plenty assigned the prior zero weight in this setting. The learned operation was reusable inside other expressions. The experiment supplied the rules for combining operations.

[Human brief](output/pdf/One_example_new_operation.pdf) · [Original plan](PROTOCOL.md) · [Numerical route](NUMERICAL.md) · [No-history plan](STRICT.md) · [Lean](OneObservation.lean) · [Strict results](results/strict.json) · [Frequency results](results/results.json) · [Previous sign test](../loop/README.md)

## Provenance

1 January 2027, Jussi Taipale and OpenAI Codex (GPT-6, reasoning setting unavailable). SAN urHASA-training-loop, H-ASA 0.5.0 and SAN contract 0.1. CPU, one numerical thread, NumPy 2.3.5, Python 3.12.16. No external data, paid API or GPU. Added an opt-in benchmark only. Shared code, defaults and main unchanged.

| Stage | GitHub commit |
|---|---|
| Parent | [0bba98e](https://github.com/jutaipal/self-abstracting-networks/commit/0bba98e02d6df2c205dac132d0d1d875520a0c2a) |
| Protocol | [10faa28](https://github.com/jutaipal/self-abstracting-networks/commit/10faa2861ec01e8710f6dbb302ac683887d8daee) |
| Numeric baseline | [bc59c7b](https://github.com/jutaipal/self-abstracting-networks/commit/bc59c7b265d090d57b81e05d93f8c53ab10c118a) |
| Frozen mixing weights | [566920d](https://github.com/jutaipal/self-abstracting-networks/commit/566920d4b22f38b62003b9a7d71637442e8b4a6b) |
| First audit | [6855289](https://github.com/jutaipal/self-abstracting-networks/commit/6855289475d4f20eb321f3c040a9159bfa39e82a) |
| No-frequency protocol | [5a04114](https://github.com/jutaipal/self-abstracting-networks/commit/5a04114414fee81484c4e24760a135e1fc9ea0c1) |
| No-frequency results | [544062e](https://github.com/jutaipal/self-abstracting-networks/commit/544062e3dc97bbd836bfe7fa4917d6ebdabbd32e) |

## What was learned

1. [Semantic Composer](../../../san/visionary/semantic_composer.py) fit six anonymous two-input datasets per bank, 1,536 noiseless continuous samples each. Keep selected numerical terms, round weights to integers and check the source residual. All 144 source fits across 24 banks passed. The simulator uses a product plus linear terms. SC offers these feature types. The two coefficients, interaction sign, input order and operands are hidden. The allowed integer form and reliable source evidence are strong assumptions.
2. [The adapter](tables.py) generates up to two calls to any learned operation, either tree, all input permutations, repeated operations, single calls and projections. This is a new bounded search around existing SAN components. It supplies the nesting grammar. It never fits a three-input rule to target training data. There are 3 + 36 + 432 = 471 programs before collapsing equal functions. With repeated ports allowed there are 2,001. Each candidate's evaluations on a four-by-four-by-four lattice are **internal predictions**. Exact integer replay validates interpolation in the 19 nonconstant monomials of total degree at most three. Four values per axis distinguish these polynomials. The independently generated unknown targets have a nonzero xyz coefficient, which no single stored function can have.
3. An observation is one integer triple in [−16,16]³ and one scalar response. The active condition evaluates the predictions for 64 unlabelled triples and chooses the first maximising the number of distinct responses. It asks for one answer. The random comparator uses the first triple. The response filters candidates by equality, sign (>0) or signed eight-bit clipping. The cautious learner abstains unless one function remains. A separate forced-choice score gives 1/k credit to the truth in a k-way top tie. It measures exact rule recovery, not answer accuracy at another point.
4. [The existing urH-ASA writer](../../../san/hasa/urhasa/writer.py) synthesises the selected polynomial over the learned SC operations with at most two calls, using exact rational generators. It encodes the ternary definition as a new callable symbol and decodes it again. [one.py](one.py) does this for a single survivor with access only to stored SC terms, one input and one answer. The batch verification compiles all possible outputs together after scoring, using no hidden functions as synthesis goals. It verifies all 2,877 distinct target functions in the historical study and all 2,880 in the no-history follow-up. These counts describe compiler coverage, separate from identification. The independent oracle checks each function at 32 new input tuples with absolute values 20–50, as an operand of an old operation and recursively inside itself.
5. The **direct numerical control** enumerates SC compositions with no writer. It matched the entire primary function set and its random flat recovery and singleton rates on every bank. The writer provides an executable representation. We found no unique identification advantage attributable to it. Standalone retrieval and an unrelated library both had zero exact recovery.

## No history, fresh banks

Seeds 84401–84404 calibrate and 84405–84412 test. All six operations have equal weight. There is no history identifying which operation to use. Red Plenty can adjust only reliance on a size prior and syntactic multiplicity. It fitted zero prior weight in every condition. Both the source coefficient range and frequency law changed from the first study, so use within-study contrasts. Same 360 assignments per bank, eight separate single questions per assignment. Every task resets. The 23,040 correlated rows per condition are not independent replications.

| Observation | Unique | Exact off | Exact on | Mean compatible | Brier on | Log loss, bits |
|---|---:|---:|---:|---:|---:|---:|
| One bit | 0% | 0.43% | 0.43% | 237.00 | .996 | 7.88 |
| Clipped integer | 6.5% | 10.5% | 10.5% | 154.13 | .895 | 6.42 |
| Random integer | 63.1% | 78.0% | 78.0% | 2.09 | .220 | .56 |
| Chosen integer | 93.1% | 96.5% | 96.5% | 1.08 | .035 | .07 |
| Random, allow repeated ports | 40.3% | 58.0% | 58.0% | 5.53 | .420 | 1.26 |

Active selection increased unique identification on all eight test banks. Absolute answers reached 11,643. A scalar can carry many bits. Clipping saturates, so it gives no estimate of the best use of eight bits. The strict test changed source families after the historical experiment and is exploratory.

**Worked example.** In 84405 the first random input (0, −16, 16) produced −2432. Among 471 alternatives only u0(u1(z,x),y) matched. Here u0(a,b) = 2a − 10b − ab and u1(a,b) = −9a + 7b + ab. The intermediate value was −144. The new definition has a 40-bit conditional code given the six learned operations, symbol order and interface. This excludes training, the dictionary, search, selection and transmission costs. No net compression claim.

## When Red Plenty helps

First study, 84301–84304 for calibration, 84305–84312 for testing. The supplied marginal frequencies are synthetic historical rates proportional to rank to the power −1.5, permuted between banks. They are a probabilistic hint about frequency. No task-specific source identity, order, sign or intermediate output is disclosed. Weight the 360 assignments by the product of frequencies of the two distinct operands and integrate exactly. The uniform and reversed conditions change the task weights while holding predictions fixed.

| Random exact integer | Flat off | Plain frequency | Red Plenty | Unique | Flat Brier | Frequency Brier | Mixed Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 77.4% | 82.3% | 82.3% | 63.3% | .226 | .231 | .210 |
| Equal | 76.8% | 75.0% | 75.0% | 62.7% | .232 | .331 | .259 |
| Reversed | 76.4% | 69.2% | 69.2% | 62.5% | .236 | .417 | .298 |

The original primary contrast was +4.93 percentage points in eight of eight banks, exact two-sided paired sign randomisation p = 0.0078125 under bankwise exchangeability. The disjoint coefficient bank partition is shared, so interpret this as a conditional pilot. All secondary comparisons are descriptive. Chosen examples under stable frequencies gave 94.7% unique, 97.3% flat and 98.1% mixed exact recovery. The test condition was never used to select a mixing coefficient.

[Red Plenty](../../../san/hasa/red_plenty.py) fits one convex mixing coefficient per measurement regime. Each distinct compatible function gets equal weight in the flat arm. The structural prior gives a third to each call count, weights histories independently, and sums masses across equivalent programs. Normalise each arm over compatible functions. The mixer minimises conditional squared error on the four calibration banks with 35% worst-bank weighting. For outcome mass p and conditional class frequencies q the regression streams and target are multiplied by sqrt(p times number of classes). This is a class-probability regression objective. Its worst-bank score omits the irreducible conditional variance per bank. Reported Brier scores use the actual one-hot labels. For random inputs the prior weight was 0.45. Any positive mixture with a uniform distribution preserves the popularity ranking within a tie. The accuracy tie with plain frequencies follows algebraically. The mixed probabilities improved calibration on stable data.

## Falsification, limitations and provenance of the executable path

* Entire task trajectories were permuted within bank. Under equal weighting the shuffled random mixed recovery was 0.21%. A spurious singleton was common with this corrupted mapping. Under a genuine function outside the grammar, adding one to every output, the strict method falsely reported a unique match in 5.8% of random cases and 5.0% of chosen cases. No program in the class has a nonzero intercept. This is a direct counterexample to unrestricted discovery.
* [Five Lean statements](OneObservation.lean) establish the collision obstruction, sufficiency within a class, loss under quantisation, the two-output ceiling and open-world ambiguity. A decoder with fixed memory cannot distinguish functions producing the same answer at its chosen input. Lean verifies these generic statements only.
* Split tests check exact target identity up to sign across banks, blind input choice, no within-bank input-pool duplicates, nesting outside the support range, independent SC re-fit, and invariance to operation order. Source and query domains differ in arity. Calibration and test share a grammar by design. Prior weights, search and source data are additional resources. Eight banks per study are the units for inference.
* [UR-ONE-01 and UR-ONE-02](../../../BUGS.md) are resolved in this benchmark. The two initial draft failures and the standalone command failure are recorded in the [audit plan](NUMERICAL.md) and bug log. Both standalone scoring and independent source replay now reproduce the archived scores. No edits were made to shared SAN code.
* A one-thread historical audit including source replay and calibration took 12.48 s and 58,788 KiB peak RSS in this environment. No comparative speed claim. The [raw historical](results/SHA256SUMS) and [strict](results/STRICT_SHA256SUMS) manifests span 37 outputs, replayed byte for byte. Per-bank JSON holds every condition and replicate, term codes and aggregate measurements. NPZ contains input pools, chosen indices, target coefficients, answer arrays, candidate coefficients and probability masses. See [generator](terrain.py), [scoring](run.py) and [frozen strict data](results/strict_frozen.json). The calibration file also stores the numerical baseline metrics for auditing. The isolated entry point discards these and receives only source terms.
* Twelve benchmark tests and 35 existing urH-ASA, SC and Red Plenty tests passed. No PWM500, LLM or connectome claim. No experimental evidence here for beyond-grammar inference or for learning a new combining operator ex nihilo.

## Adapter replay after the numerical study

The [symbolic replay](symbolic.py) uses the same banks, input pools, questions and label budgets. It refits SC, translates the selected terms **before composition** and evaluates exact polynomial signatures. The [source adapter](memory.py) implements negation through subtraction on scalars, arrays and formal generators. The historical source compiler uses four operations per term. The wider coefficient range in the no-history experiment allows five for terms such as −10x. The cap of two calls to the resulting learned operations is unchanged. The [inference adapter](infer.py) preserves task and hypothesis axes around the vector mixer. Its summation order matches the numerical reference for the ≥0.9 diagnostic. The reference's finite-precision boundary is preserved.

[Results](results/adapter/summary.json) include the original frozen mixer and a second fit to one-hot class labels on the calibration banks. The frozen arm is the direct reproduction. All 5,757 distinct target operations passed nested execution. Across 16 evaluation banks the largest absolute score discrepancy over five conditions and eight trials was 4.09 × 10⁻¹⁴. The second fit adds the conditional variance back to each bank's loss. This can change which bank has the worst loss. Only the historical clipped condition changed its prior weight, from 0.100 to 0.125. The ranking was unchanged. Every no-history prior weight remained zero. Each compressed per-bank JSON contains all five observation conditions, replicate scores, assignment indices and callable codes. The adapter codes expand SC terms to native arithmetic and therefore have a different length from the original codes over stored operations. Existing raw results and the brief are unchanged.

## Reproduction

Use a disposable checkout because replay writes results. Run from the repository root. Lean 4.16.0, Python dependencies above, ReportLab and Liberation Sans for the brief.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup python -m pytest -q tests/test_urhasa.py tests/test_urhasa_discovery.py tests/test_red_plenty_hasa.py tests/test_semantic_composer.py > /tmp/san-one-existing.log 2>&1
cd benchmarks/urhasa/compose_one
nohup lean OneObservation.lean > lean.log 2>&1
nohup python numeric.py > direct.log 2>&1
nohup python run.py calibrate > calibration.log 2>&1
nohup python run.py score > historical.log 2>&1
nohup python audit.py > source-replay.log 2>&1
nohup python strict.py > strict.log 2>&1
nohup sha256sum -c results/SHA256SUMS results/STRICT_SHA256SUMS > integrity.log 2>&1
nohup python symbolic.py > adapter.log 2>&1
nohup sha256sum -c results/adapter/SHA256SUMS > adapter-integrity.log 2>&1
nohup python -m unittest -v test_one test_evidence test_adapter_replay > tests.log 2>&1
nohup python one.py 84405 0 -16 16 -2432 --red > one.log 2>&1
nohup python brief.py > brief.log 2>&1
```

## Future directions

* **Existing data, assumed utility.** Hold out entire interaction families in the PWM500 benchmark. Reject transfer unless it beats equal-cost direct composition on rare mechanisms.
* **Active acquisition, demonstrated here only.** Compare a second disagreement query with repeating the first under output noise. Require lower false uniqueness at equal measurement cost.
* **Exploration, deferred at the grammar boundary.** Infer the available nesting patterns from source tasks. Allow an unseen combining law and compare with broader search on untouched banks.
* **Open wall.** One observation alone cannot certify that the true function belongs to the grammar. A second independent measurement can reject alternatives. A prior alone cannot remove that obstruction.
