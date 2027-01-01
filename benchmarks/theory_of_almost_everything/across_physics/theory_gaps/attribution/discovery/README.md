# Learning a boundary from anonymous, unreliable controls

1 January 2027 · [Parent attribution study](../README.md) · [Protocol](PLAN.md) · [Frozen inverse](https://github.com/jutaipal/self-abstracting-networks/commit/50cc9dea31ce12d4839fc59913df9585b9c84505) · [Proof audit](proof.log) · [Results](results.json) · [Questions](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-blind-boundary.md)

**An observer can recover which accessible controls act before a common merge under a testable model of retries.** The observer needs no component names, count, order or known replay rates. A physical stage that never changes any accessible response remains invisible. A weak overlap can also mimic a clean split at finite precision.

## 1. What can be known in any universe?

[Limits.lean](Limits.lean) proves an exact criterion. Fix the feasible worlds, allowed experiments and what counts as the same boundary. For a particular attainable record the boundary is determined exactly when all compatible worlds agree on it. For a decoder to work on every record with independent errors bounded by e on a common grid, **every pair of worlds with different boundaries must differ by more than 2e on some accessible measurement**. Otherwise the two error boxes share a transcript. The proof constructs that transcript. A common error limit is different from a probability of misclassification.

This leaves the choice of what a boundary means. Here each anonymous control reaches a set of hidden effects, its *footprint*. A direct edge joins a smaller footprint to a strictly larger one with no intervening accessible footprint. A fork has at least two incomparable direct inputs. We seek the last such fork and its direct inputs, allowing more single-stage operations above it. We also score the entire graph. We decline to name a unique tree in the presence of duplicates, crossings, disconnected maxima or no fork.

Dividing one hidden effect into two effects with identical control responses and the same total weight changes no retry law, even for arbitrarily long sequences. Thus an observable edge can span many unobserved physical stages. The proof is about the accessible hierarchy. It cannot certify the absence of hidden stages or locate the ultimate cause of randomness.

## 2. Derivation before simulation

On each pair of runs, an unobserved effect is selected with positive weight. An action i that covers the effect captures it with unknown chance qᵢ. Each attempt is independent conditional on the effect, including a second attempt with the same action. The rate is stable across the effects that action reaches. Any successful attempt suffices. Success makes the readings agree. Otherwise the two readings are independent fair bits. Only the disagreement frequency D is observed.

Let Wᵢ be the weight reached by i and Wᵢⱼ the weight reached by both i and j. Define G(S) = 2[D(empty) − D(S)] and Hᵢⱼ = G(i) + G(j) − G(ij). Counting the double capture once gives

$$
G_i=q_i W_i, \qquad H_{ij}=q_i q_j W_{ij}.
$$

The repeated action gives a second equation for its unknown reliability. For positive single gains the inverse is

$$
q_i=H_{ii}/G_i,\quad W_i=G_i^2/H_{ii},\quad
W_{ij}=H_{ij}G_iG_j/(H_{ii}H_{jj}).
$$

[Recovery.lean](Recovery.lean) proves these recovery identities in cross-multiplied form for the single, repeat and containment calculations with integer weights and rates on a common denominator. Containment needs only the equality

$$
i\subseteq j \quad\Longleftrightarrow\quad G_j H_{ij} = G_i H_{jj}.
$$

Disjointness is equivalent to zero overlap. The proofs lift containment to all direct edges and the terminal cut, even when alternative worlds have different hidden populations. The probabilistic assumptions enter through the specified expected gain law. The checker does not prove that an arbitrary experiment obeys that law.

**Why allow retries?** In the exact counterexample one control reaches both equal-weight effects with probability 1/4 and another reaches one with probability 1/2. Exchange their roles. All single and distinct-pair responses agree while the containment direction reverses. A repeat separates them. This proves a necessity example. It does not establish that all 36 acquired settings are always minimal.

## 3. What urH-ASA was given

[replay.py](../../../../../../san/hasa/urhasa/replay.py) gives UrHASA.fit the factorization of the five observable moments as exponent vectors over five formal quantities and the goal of translating between the two vocabularies using products and quotients. It enumerates terms, checks equality over the free monomials, encodes, decodes and evaluates the inverse. The [151-bit conditional packet](survey.json) determines which singleton, mixed and repeated measurements to request. The assumed capture law, the contrast defining H, the meaning of footprint containment and the target of a last common merge are supplied. No complete graph, arm count, control identity or numerical calibration is supplied. There is no prior over physical theories.

For seven anonymous actions the survey comprises one reference, seven single actions, seven retries and 21 distinct pairs. [Blind inference](blind.py) sees only the survey and counts. All 35 distinct triples are withheld from fitting. No topology or numerical rate was selected on these outcomes.

Counts carry a raw rate radius of ceil(sqrt(8N))/N with N paired observations. Exact rational interval arithmetic propagates this through the expressions. The first decoder requires a minimum positive weight of 1/16 in the tested regions. A region is absent if its upper bound is smaller than this minimum and zero is feasible. A strictly positive lower bound excludes absence. Conflicts and unresolved comparisons cause abstention. These are sufficient tests. Jointly processing correlated uncertainties could identify more cases. The interval rule is conditional on the errors falling inside the bounds.

## 4. Blind tests and held-out predictions

[Generator](sample.py) · [Key](key.jsonl) · [Scoring](score.py) · [Per-case decisions](outcomes.csv) · [Triple forecasts](predictions.csv)

Eight independent seed blocks contain 96 trees, balanced across two, three and four immediate inputs. Half have an extra later unary stage. Half have a positive private contribution at the merge. The identity order is randomly permuted. Simulated success probabilities range from 0.50 to 0.94. Thirty-two additional worlds are chains, ties, crossing footprints or forests. Independent draws can repeat tree shapes. This experiment tests recovery across nuisance values and structures in one mechanism family.

| Pairs per setting | Correct cuts of 96 | Wrong cuts | Abstentions | Overlap baseline correct cuts |
|---:|---:|---:|---:|---:|
| 4,096 | 0 | 0 | 96 | 0 |
| 65,536 | 0 | 0 | 96 | 0 |
| 1,048,576 | 0 | 0 | 96 | 57 |
| 4,194,304 | 13 | 0 | 83 | 68 |
| 33,554,432 | 96 | 0 | 0 | 68 |

The baseline uses the inclusion order of overlap neighborhoods, breaking ties by single gain. It often makes more correct calls at lower precision. At the highest dose it gets 66 entire trees right, versus 96 for calibrated inversion. All 32 negative controls receive no unique cut. All 672 calibration and footprint intervals for the positive worlds contain their true values. Whole-control permutations preserve the internal correlations of the data. Among 9,999 independent relabellings, the best score was 6/96 versus 96/96 observed (plus-one permutation p = 0.0001). This is a test against arbitrary alignment in simulation.

* The solver also examined mass at the discovered fork outside the union of the immediate inputs. It correctly called 44/48 positive and 43/48 zero, with nine unresolved. Such mass could belong to an uninstrumented intermediate stage. It is not proof of randomness generated by composition.
* For 3,360 unseen triples, interval midpoints and the recovered hierarchy gave mean absolute error **0.001334** in disagreement probability. Omitting the three-way intersection gave 0.008755. Using only the largest single gain gave 0.068135. Triples share worlds. These are 96 groups of predictions.
* Assuming perfect replay, or making retries share the original success or failure, left all 96 positive cases inconsistent with the original decoder. Removing the effect floor without replacing it with structural information left all 96 unresolved.
* Synthetic binomial sufficient statistics make this inexpensive computationally. The largest survey still corresponds to over 1.2 billion pairs per world. No laboratory feasibility follows.

## 5. Can we drop the positive effect floor?

[Second protocol](FOLLOWUP.md) · [Frozen alternative](https://github.com/jutaipal/self-abstracting-networks/commit/a7fe7a9dcebaff6f89a50068dc55a5200ab0db65) · [Lean test](Laminar.lean) · [Fresh scores](fresh.json) · [Counterexample and generator](followup.py)

After seeing the first scores, we tested a different assumption on **fresh** worlds. Suppose every pair of distinct, nonempty reachable sets is nested or disjoint. Exactly one of three regions is missing — the intersection, left only or right only. The two other regions can be certified by positive lower bounds without a numerical minimum size. Lean checks the exclusion criterion on that three-case menu and the strict product test. The alternative rules out arbitrary crossings by assumption.

The second decoder recovered 78/96 complete trees at the highest dose, abstained on 18 and gave no wrong cut in that sample. It recovered 34 at 2²² pairs and 2 at 2²⁰. Seventy-seven of the 96 trees had some mass below 1/16. No unique trees were called on the 32 ordinary negative controls. **The adversarial crossing defeated it.** A shared mass of 10⁻⁷ was too small to resolve and the algorithm reported two separate arms on the rounded response. This is a false boundary under a violated assumption.

**Goal** — determine a physical interface without an intervention model. **Where the evidence stops** — identical accessible response laws allow different internal splits. **Clue** — a repeated action alone resolves the exact reversal example. **What could change the answer** — a new control with different access to the proposed hidden stages, or an independent bound on actuator effects. **Smallest discriminating test** — vary whether a retry shares its failure with the first attempt, and independently check a pair predicted to be disjoint for a small shared response.

## Reproduction

Lean 4.16.0 with Std, Python 3.12.16 and NumPy 2.3.5. From this directory, run the commands in order.

```sh
export PYTHONPATH="$(cd ../../../../../.. && pwd)"
nohup sh verify.sh > replay.log 2>&1
cmp replay.log proof.log
nohup python freeze.py > freeze.log 2>&1
nohup python sample.py > sample.log 2>&1
nohup python blind.py > blind.log 2>&1
nohup python score.py > score.log 2>&1
nohup python check.py > checks.log 2>&1
nohup python followup.py > fresh.log 2>&1
sha256sum -c SHA256SUMS
```

The [audit](proof.log) covers 19 declarations with only standard Lean foundations. [Checks](check.py) cover all 2,744 small exact three-control systems in the declared test grid, including 432 forks. The proofs and numerical outputs replayed byte-for-byte. The Python implementation and sampling distribution were checked separately from the Lean proofs.

Rows of n*.csv, sticky.csv and unseen.csv follow key.jsonl, with survey order for training, control index for repeated-failure counts and lexicographic triple order for testing. The fit*.jsonl files precede scoring. The follow-up uses fresh_key.jsonl and fresh_records.jsonl. Generator seeds are 36001–36008 and 46001–46008, with independent sampling and permutation streams specified in the scripts.
