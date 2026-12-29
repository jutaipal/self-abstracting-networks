# When does injecting a feature pay?

[Mission and initial predictions](MISSION.md) · [Derivations](THEORY.md) · [Russian sources and related work](SOURCES.md) · [Verification](verification.txt)

**Knowing the right size can still leave 56 possible answers.** In this pilot 12 labelled examples and an informative shortlist gave 244 recoveries versus 253 from 48 examples with direct search. An equally strong but irrelevant cue defeated a hard filter. No general feature-first advantage or compute saving follows. All results concern small synthetic systems.

## Fresh paired comparison

We used the first 256 seeds to motivate a [follow-up plan](FOLLOWUP.md), committed before generating 256 fresh seeds. Each cell counts independently confirmed correct triples out of 256. All methods know the correct interaction order, amplitude, sign and noise level. The common component is fixed. Only the identity of the triple is unknown.

| Discovery examples and cue | Direct, all 56 | Hard, four | Soft, all 56 | Fallback | Random soft preference |
|---|---:|---:|---:|---:|---:|
| 12, aligned | 187 | 244 | 229 | 188 | 178 |
| 12, absent | 190 | 20 | 179 | 188 | 182 |
| 12, misleading | 189 | 0 | 174 | 186 | 179 |
| 48, aligned | 253 | 253 | 253 | 253 | 253 |
| 48, absent | 253 | 22 | 253 | 253 | 253 |
| 48, misleading | 253 | 0 | 253 | 253 | 253 |

In the 12-label aligned regime a soft preference gained 16.4 percentage points over direct search (paired normal approximation, 95% interval 11.9 to 20.9). It lost 5.9 points with a misleading cue (interval 3.0 to 8.7 points lost). In the aligned regime hard filtering reduced rare MSE from 1.109 to 0.203, but in the misleading regime raised it from 1.078 to 4.125. Hard filtering with a wrong cue confirmed eight wrong deployments out of 256. Prevalence-weighted excess MSE is rare MSE divided by 121. The intervals are descriptive, with no multiple comparison correction. Use the paired wins and losses for small counts.

**Decision under uncertain cue quality.** Suppose only the aligned and misleading regimes occur, with aligned fraction $w$. Value a correct confirmed identification at one unit and initially ignore all other costs. Soft preference gains $(42w-15(1-w))/256$ per task on these data. Hard filtering gains $(57w-189(1-w))/256$. The estimated break-even fractions are 26.3% and 76.8%, respectively. With an extra net charge $c$ per task in the same units, the soft rule needs $w>(15+256c)/57$. These are point estimates in a chosen two-regime mixture. They are neither general thresholds nor estimates of $w$ for real data. Including the absent regime, wrong-deployment losses or different label counts changes the decision.

**Cost.** An aligned fallback averaged 33.66 supervised scores with 12 labels and 4.20 with 48, versus 56 for direct. It used 55.19 and 56 with misleading inputs. The screen itself consumes 70 fourth moments on 512 separate unlabelled cases, or 35,840 row-by-candidate products. Direct search scores only 672 or 2,688 such rows. The hypothesis that injection necessarily saves total work fails here. With 12 labels and aligned cues, fallback saves 22.34 supervised scores per task. Its screen must cost less than that on average to save compute. Sharing across tasks requires a genuinely reusable cue. The scripts count the stand-alone cost of each policy while sharing calculations for reproducibility. They do not measure independent wall times.

## Exact population and code

The [full landscape](landscape.csv) is a separate noiseless population calculation. Take eight signs $x_0,\ldots,x_7$. The common context (120/121) has independent fair signs and output $x_0$. In the rare context the first seven signs are independent and $x_7$ agrees with $x_1 x_2 x_3$ with probability 3/4. The output is $2 x_1 x_2 x_3$. The gate is public. Means, thresholds and features are fixed before comparison. This is a description length of the model plus separate risk constraints. MSE is not a bit count.

- Common rule is zero or one coordinate. Send a presence flag and, when active, its three-bit index.
- Rare rule is zero or one product of one to three coordinates, with amplitude in {0, 1, 2}. Send a two-bit cardinality, then two amplitude bits for nonempty supports and three bits per sorted coordinate. A zero amplitude can reserve slots. In the alternative code send a lexicographic support rank in the minimum fixed width at that cardinality. These are prefix-decodable conventions. Neither is asserted optimal.
- There are $9(1+3(8+28+56))=2493$ descriptions. In [subsets.csv](subsets.csv), columns 3 and 4 refer to the zero-based positions of costs in the in-memory model table before the CSV ID. ID numbers are zero-based. Requirement flags 1, 2, 4, 8 mean $121\,\mathrm{MSE}\le4$, rare MSE at most 3, zero rare probability of absolute error at least 3, and worst absolute error at most 3. `cat4` is four times the rare probability. The worst-error threshold is redundant on the efficient frontier. All 15 nonempty subsets and both codes were tested.
- `no_proxy` forbids coordinate 7 in the rare term. `no_triple` forbids support {1,2,3}. With mean and rare limits the proxy saves six bits (11 versus 17), or three in the rank code. Adding the zero-catastrophe requirement forces the true triple within this language and removes the proxy advantage. Some tied shortest codes have extra error. Preserve ties or compare losses secondarily. The file records one witness per minimum.
- Neighbours differ by changing the common selector or toggling a rare variable, with free amplitude refit. Of the 2,493 codes exactly six are nondominated globally and the same six locally at radii one and three. These local counts use the full five coordinates including size. [Minimax paths](barriers.csv) hold the common predictor fixed. The wrong injected edge proposes support {5,6,7}. A path is written as decimal bit masks. [Theory](THEORY.md) explains why changing the objective or edit rule matters.

## Sampled design and controls

[Population](population.py) · [Solvers](proposals.py) · [First pilot](trial.py) · [First results](results.csv) · [Fresh policies](followup.py) · [Fresh results](followup.csv)

For each seed choose a uniform target triple $T$ among 56. In the rare context the clean target is twice its product. Add independent Gaussian noise of SD 2. Aligned inputs have a group of four signs containing $T$ whose product has mean 1/2. Misleading inputs have the same dependence on four variables disjoint from $T$. Absent inputs are independent. All other nonempty products have zero expectation. Thus the cue identifies a group, leaving four possible triples. Under all three regimes a wrong triple is uncorrelated with the target. It gives rare excess MSE 8, catastrophe rate 1/2 and worst absolute error 4. Abstaining gives 4, zero and 2. The correct triple gives zeros. All deployment metrics use the noise-free conditional mean.

We separated streams for the unlabelled screen (512), discovery (first 12 or all 48), confirmation (32) and permutations. The exact population test uses no fitted test rows. Seeds 291001–291256 and 292001–292256 are disjoint. Within a seed the arms share the data and nested sample sizes. The regimes are paired, so do not pool these observations as independent replicates. The proposer sees no target, informative column index or cue label.

The screen selects the four-set with largest empirical product mean and proposes its four triples. Direct scoring maximises the candidate dot product with discovery labels. Trial arms use blind prefixes or screened prefixes of size 4, 8, 12 and the full reference. The abstract 12-unit comparison charges the screened prefixes 8, 4 and 0 units respectively. These charges illustrate sensitivity, independently of the measured operation counts. See [exact coverage](budget.csv). The first aligned shortlist covered all 256 targets and recovered 250 with 12 labels, versus 193 for the full reference. In the wrong regime it covered none.

In the fresh study soft preference adds $\log 13$ to the four selected log likelihoods, leaving all 56 eligible. Random preference does the same for four blind candidates. Fallback tests four first and expands to 56 unless the top log likelihood ratio against a zero mean exceeds $\log(56/0.05)$. This threshold is a heuristic for spending compute. It grants no permission to deploy.

Each policy sends one frozen nominee to confirmation. Deploy only with at least 22 of 32 sign agreements. The probability under independent fair signs is 0.02505. Permute labels separately inside discovery and confirmation for controls. The most extreme follow-up cell passed 15/256 shuffled nominations. Shuffling a real signal can retain matching rows. In a separate [audit](null_audit.csv) of 65,536 trials, an independent null passed 1,626 times and permuting responses against the true feature passed 2,279 times. Report the shuffled controls separately. The 0.02505 calculation is per independent nominee under the fair-sign null, with no guarantee for a policy selected using confirmation results. Repeatedly querying the confirmation sample would invalidate it.

## Smooth control

[Training](spring.py) · [Raw fits](spring.csv) · [Proof boundary](Spring.lean)

Each arm gets the exact same correct feature. With penalty/frequency ratio 0.75, starting all factors at 0.05 leaves rare MSE 4. Starting at one or temporarily increasing the relative rare weight 121-fold gives 0.469 after returning to deployment weights. Direct ridge on the supplied feature gives 0.735. At ratio 1.25 all three factorised starts collapse. Direct scalar ridge retains a signal. The unpenalised analytic refit reaches zero in both parameterisations. This toy does not compare discovery architectures. It isolates how parameterisation changes the penalty and separates trapping from a true optimum at zero.

## Reproduction and limits

From this directory run `nohup bash verify.sh > local-verification.log 2>&1` on Linux with Lean 4.37.1, Python 3.12.16 and NumPy 2.3.5. The verifier builds in a fresh directory, checks axiom dependencies for 14 Lean theorems, regenerates all CSVs and compares bytes. [Independent checks](audit.py) also use analytic moments and recompute summary counts from the raw records. The Lean files prove specific implications. Enumeration, distributions, gradient descent and interpretation remain outside those proofs.

**Goal.** Predict which feature proposals deserve compute before knowing the answer.

**Where I stopped.** The hint was deliberately strong and its reliability unknown to the solver. The small language and supplied interaction order remove much of real discovery. The graph does not model all neural training dynamics. No end-to-end or PWM500 advantage has been demonstrated.

**Clues toward a solution.** A prior can improve selection even after scoring every candidate. That is statistical regularisation. A jump that only cuts path height has a different benefit. Test both against a solver allowed the same information and actual spend. Calibrate reliability on independent tasks with unseen mechanisms and include weak and conflicting cues.

**Likely unlock.** An inexpensive predictor of cue reliability and saved work, validated on new worlds with a predeclared abstention or fallback policy. Proceed to a matched architecture study only if gains survive equal information, encoded feature costs and meaningful compute accounting.

29 December 2026 · Codex · jutaipal/self-abstracting-networks · particular-algorithm-objective · Linux x86-64 CPU
