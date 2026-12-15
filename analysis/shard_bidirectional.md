# Bidirectional shard learning (2026-12-15)

Motivated by the shard extension in [motifscan, src/extend.c](https://github.com/jutaipal/motifscan/blob/23e4fc8192a292f8a25c2bdb7f64f1abb25a84cb/src/extend.c#L827-L895). The general idea is to subtract what is expected under the current parent rule before adding specificity. For supervised squared error, score a candidate by its residual association, refit parent+candidate, and check incremental predictive benefit on an independent wake batch. This is related to forward stepwise selection, matching pursuit and sparse polynomial regression; no novelty claim for these operations individually.

## Reproduction
Node.js, no dependencies:
    node experiments/shard_bidirectional.js 16 > results/shard_bidirectional.tsv
    node experiments/shard_block_growth.js 16 > results/shard_block_growth.tsv
    node experiments/shard_lasso_control.js 16 > results/shard_lasso_control.tsv

5760 + 7680 + 1920 = 15360 seed/task/phase/method evaluations. First larger attempted 12-variable run timed out; executed smaller 9-variable pilot instead. No external data. Seeds 0–15 in first pilot; 16–31 in block and L1 comparisons, exactly matched random training/confirmation batches in latter two. Ten phases, each 128 training + 128 separate confirmation observations. Inputs uniform binary (nine variables). Candidate dictionary of 129 nonconstant Walsh monomials of degree <=3, plus intercept. All true terms in this dictionary. Noise iid Gaussian SD 1 plus a fresh random nonzero Walsh nuisance term of amplitude .8 per batch (which can by chance overlap a true feature). The population test metric is exact sum of squared coefficient errors by Walsh orthogonality, equivalent to noiseless expected squared prediction error over all 512 states. No test samples or labels used to choose models. Tasks: zero, 5 overlapping terms (including triple with no active degree-two parent), pure pair and triple interactions (XOR), conditional term active on 1/4 of input states plus main effect (five Walsh terms; not an extremely rare case), 30 nonzero pair interactions each magnitude .2, switching (three terms, one replaced after phase 5). Dense truth has energy 1.2; its arbitrary signs drawn once per seed.

Training stores exact sufficient statistics (Walsh transform of state counts and target sums) for linear fitting and residual associations. No individual sequence retained after batch, but the current 2*2^D statistics are exponential and invertible to per-state counts and target sums; this is NOT yet the desired low-memory nonmemorizing implementation. Active representation is sparse, separate from discovery memory. Ordinary methods accumulate statistics; discounted ones multiply past stats by .65 each phase. Intercept is always fitted. Restricted one-step proposal requires an active immediate subset for degree>1; jump proposal allows any degree<=3. Candidate ranking by squared residual association divided by 1+.08*(degree-1), no exact residualized-feature variance correction. Refit selected support with ridge .02 (intercept unpenalized). Independent confirmation of a single added term uses mean paired loss gain >1.5 SE + .004. Bidirectional also considers deleting weakest coefficient and requires lower bound of loss gain >-.015 (one SE), a heuristic equivalence margin; chooses between addition/deletion by heuristic net gain. No globally calibrated multiple-testing or sequential error guarantee. One addition/deletion per phase in pilot 1.

Block version ranks inactive terms by residual score, proposes nested sizes 1,4,16,32, refits and selects a block if mean gain-.004*k>2.25 SE, also allows a single deletion. Thresholds not calibrated or optimized; block and single-step search budgets differ, and block support can include noise. Current group is an unstructured bundle, not a single learned reusable generating rule. Dense ridge baseline fixed lambda .15; dense-pruned selects nested top coefficients sizes 1,2,4,8,16 via confirmation and refits; it cannot represent all 30 true terms simultaneously and is not a strong dense-truth control. L1 control uses warm coordinate descent up to 24 sweeps per lambda [.4,.2,.1,.05,.025], selects by same confirmation MSE, no unpenalized refit; tolerance not verified against a solver, grid limited and does not include arbitrarily large null penalty. Add tuned ridge and relaxed/refit L1, group lasso and matching pursuit controls before scientific superiority claims. Different validation selection rules favor different accuracy/sparsity tradeoffs. All methods use the same fixed dictionary; these are not neural networks or end-to-end feature discovery.

## Pilot 1, final-phase mean population MSE (16 seeds)

| Task | One step | Jump | Bidirectional | Bidirectional decay | Dense ridge | Dense pruned |
|---|---:|---:|---:|---:|---:|---:|
| Null | .0021 | .0025 | .0016 | .0036 | .1339 | .0016 |
| Overlap | .4330 | .0091 | .0091 | .0168 | .1922 | .0860 |
| XOR | 1.5186 | .0065 | .0057 | .0094 | .1645 | .0057 |
| Conditional | .0582 | .0478 | .0478 | .0979 | .1526 | .1189 |
| Dense | 1.1979 | 1.1633 | 1.1774 | 1.1774 | .1616 | .7387 |
| Switch | .5140 | .5140 | .4599 | .0292 | .7127 | .5119 |

Jump and bidirectional recover all five overlap and both pure interaction terms on average, while one-step misses the unsupported-parent triple. Bidirectional leaves zero false terms on null at final phase (one temporary false addition total). One term per phase cannot recover 30 terms in 10 phases; weak individual effects also fail the gate. Dense failure is not proof that real complex signal cannot be learned via statistical extension.

## Pilot 2 with matched L1 control, final-phase mean MSE (16 fresh seeds)

| Task | Jump | Block | Block decay | Dense ridge | L1 | L1 decay |
|---|---:|---:|---:|---:|---:|---:|
| Null | .0044 | .0016 | .0041 | .1482 | .0163 | .0157 |
| Overlap | .0114 | .0203 | .0302 | .2085 | .0627 | .1124 |
| XOR | .0095 | .0076 | .0146 | .1844 | .0418 | .0845 |
| Conditional | .1267 | .0193 | .0353 | .1681 | .0516 | .1047 |
| Dense | 1.1589 | .1288 | .2171 | .1757 | .1268 | .2728 |
| Switch | .5057 | .4465 | .0232 | .7204 | .5546 | .1058 |

Block vs L1 on dense truth: 31.625 vs 62.75 nonzero terms, 28.25 vs 30 true terms, 3.375 vs 32.75 false terms, similar error. Conditional: block .0193 MSE with 7.875 terms (5 true, 2.875 false), L1 .0516 with 34.875 terms (5 true). Overlap single jump .0114 with 5.0625 terms; block is worse .0203 with 6.9375. Null both block and dense-pruned final mean .0016 with zero nonconstant terms; block temporarily added and removed two terms across seeds. Therefore block extension should be an option, not mandatory.

Matched discounted switch controls at phase 8/10 (switch after phase 5):
- Bidirectional decay .0788/.0212, final 3 terms all true on average.
- Block decay .0931/.0232, final 3.125 terms (3 true).
- Dense ridge decay .5856/.4074, 129 terms.
- Dense pruned decay .2155/.1842, final 3.25 terms (2.625 true).
- L1 decay .1918/.1058, final 18 terms (3 true).
- Nondiscounted jump .7816/.5057, block .7961/.4465.
Discounting explains a major part of adaptation; structural deletion improves this specific setting relative to the tested discounted controls. Stationary cases generally benefit from retaining historical evidence. No claim of optimal memory policy.

## Implications and next steps

The useful mechanism is residual-based upward/downward navigation of a representation lattice. Avoid hard heredity constraints that prevent supported pure interactions, allow a joint proposal to be supported as a whole even if every constituent has weak evidence, but search for a compact *generating rule* rather than merely retaining a large arbitrary block. Do not equate rank or number of nonzero terms with signal: 30 genuinely independent effects can require many degrees of freedom. High complexity increases evidence required, not categorical rejection.

Next: replace exponential sufficient statistics with bounded discovery sketches and compact evidence ledgers for provisional candidates; test parent-orthogonalized scores and null calibration at matched false-edit rates; represent conditional products directly as reusable primitives rather than expanded Walsh terms. Include genuine higher-order systematic rules and misspecified dictionaries, continuous data, direct matched neural and sparse baselines. Compare coordinated *removal/merging* and replacement, not only addition. Integrate with internal CNN shard proposals using verified real datasets and independent assay/sequence-family splits. This is a useful controlled proof of mechanism, not evidence of superior general-purpose neural learning.
