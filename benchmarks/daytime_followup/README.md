# Daytime follow-up: stability, weak interactions and structural correction

Continuation of the CPT001–003 numerical feature-matrix experiments. Main
objectives: accurate independent predictions, retain supported weak and
particular rules, reduce active representation complexity, and measure
future learning capacity. No claims about general neural-network superiority.

## Reproduction

Python 3, NumPy, SciPy, scikit-learn; uses the sibling
`daytime_prospective` and `primitive_transfer` benchmark source code.

```sh
OPENBLAS_NUM_THREADS=1 python sequence_memory.py --out sequence_results
OPENBLAS_NUM_THREADS=1 python sequence_memory.py --reference-scale --out reference_results
OPENBLAS_NUM_THREADS=1 python sequence_memory.py --first 68614 --out sequence_fresh
OPENBLAS_NUM_THREADS=1 python sequence_memory.py --first 68614 --reference-scale --out reference_fresh
OPENBLAS_NUM_THREADS=1 python weak_interactions.py --out weak_results
OPENBLAS_NUM_THREADS=1 python repair_abstraction.py --out repair_results
```

The default manifests record the independent seed ranges and parameters.
`means.tsv`, `by_seed.tsv` (sequential experiments) and per-run ledgers report
the original values. Positive independent error is MSE against noise-free
synthetic target, not noisy-label MSE. Repeated batches, different model
choices, nested sample sizes and amplitude conditions are not independent
replicates. The two sequential seed sets each contain 12 independent seeds;
the weak and repair tests contain 12 and 8 distinct seeds respectively.

## CPT004: stability under recurrent tasks and transient batch shifts

Source bank and initial task setup as CPT002. Every candidate model has
at most two learned groups and their quadratic terms. Fit its coefficients anew
from 56 training examples, with 48 separate validation examples, each batch.
Label noise SD is 2.5; task signal is scaled to 0.30 (0.28 for joint only).
52 batches per seed per mode:
- stable: unchanged original rule throughout;
- switch: original (12), joint-only alternative (8), original (12),
  marginal+joint alternative (8), original (12);
- transient: the switch schedule plus six misleading single observed
  batches drawn from the joint-only alternative while stable test truth remains
  the scheduled task. This is transient distribution shift, not IID noise.

A single candidate is selected using training-ranked joint residual
proposals (top three, minimum training loss plus parameter penalty). This
penalty uses the simulated known noise scale equally for the edit variants.
Compare independent refitting from scratch (three train-ranked candidates
with one-SE validation simplicity), frozen initial structure, current-only
one-/two-SE edit guard, consecutive two-batch confirmation, and pooling
current and prior evidence for the same directed transition.

Pooling retains all measured transition attempts (not only rejections),
up to six per transition and 48 total, with a ten-batch half-life.
Contextual pooling additionally downweights or rejects histories with
train-only standardized feature-response moment fingerprints of cosine
similarity below 0.5. This is correlation with the response about its mean,
not a learned task identity, nor conditional causal evidence. Fresh positive
evidence is always required before a change. No permanent veto or test truth
in selection.

### Unexpected numerical reliability failure: small-batch scaling

The first protocol used the earlier ridge with each term standardized by
the present small batch. On seed 68604, stable task, batch 28, apparently
tiny spread in a term allowed very large original-scale coefficients and
held-out errors of 3,000–3,910. This is not evidence for or against memory.
Keep all those failures in the ledgers.

Post-hoc proposed fix: lower-bound scale by previous-task term standard
deviation, estimated on 700 already available initial-task feature rows.
This fixed the severe extrapolation problem on the original seeds and on
12 fresh seeds (68614–68625), comparing original and stabilized estimators
on identical batches. Independent reference scale is a prior, not target
test information. It can over-shrink genuinely distribution-shifted features.
The new implementation retains per-subset scale vectors, not the 700
observations, and exactly reproduces the first reference-run seed.
Source fitting and scale estimation cost not included in candidate-fit count.

Fresh 12-seed stable task:
| Method | Original mean error | Stabilized mean error | Original worst batch | Stabilized worst batch |
|---|---:|---:|---:|---:|
| One-SE | 1.895 | 0.893 | 461.417 | 3.974 |
| Two-SE | 4.673 | 0.763 | 1523.547 | 3.974 |
| Frozen | 4.667 | 0.758 | 1523.547 | 3.974 |

### Memory result on fresh stabilized run

| Method | Stable error | Genuine switches error | Transient contamination error | Bad edits in stable batches |
|---|---:|---:|---:|---:|
| Frozen | 0.758 | 1.034 | 1.099 | 0% |
| One-SE | 0.893 | **0.973** | 1.135 | 6.6% |
| Two-SE | 0.763 | 1.039 | 1.248 | 0.3% |
| Two successive confirmations | 0.758 | 1.053 | 1.179 | 0% |
| Pool previous evidence | 0.876 | 1.010 | 1.160 | 4.5% |
| Context pool | 0.899 | **0.973** | 1.135 | 6.7% |

Bad edit = structural change to a subset not containing both required
matched groups, per batch. Original-task return occupies most of the
schedule; frozen performs relatively well in aggregate, but in the
two actual alternative phases one-SE yields 0.973 error and 59.4% group
recovery versus 1.719 and 0% for frozen. Two-SE yields 1.328 and 30.7%;
consecutive yields 1.403 and 18.2%; transition-only pooling yields 1.084
and 54.7%. Context pooling is nearly inactive on noisy data (only ~0.037
matching prior records per comparison during switches); its cost is
substantial relative to the small active model (~789 stored floats as
a proxy, including fingerprint and statistics, excluding discrete keys).
No convincing predictive benefit from contextual rejection memory.
Pooling reduces some bad edits but can delay real switches. Stricter
validation and persistence have similar tradeoffs. One-SE is a heuristic,
not a formal sequential false-discovery guarantee. Baselines refit all
coefficients every batch instead of retaining an old fitted function;
future work should compare coefficient/evidence-sufficient-statistics
retention and change-point detection with matched total storage.

## CPT005: weak particular interaction atop an established rule

Known generator has a persistent original target and optional product of
two dormant true groups (amplitude 0, .5, 1, 2, 4, 8). Learned group bank
and initial base model are selected without target pair identity. 60, 160,
400 nested train samples; 120 validation (60+60 for replication), 1800
independent test; noise SD 1.5. Candidate pairs exclude interactions already
in base. Rank one joint-product term by standardized training residual
correlation after projection out of base. Compare marginal-only group
ranking, fitting all candidate products, raw-feature product screening,
no residual, no guard, one-/two-SE validation or split replication
(both halves positive plus pooled one-SE). All selection on train/val.

Fresh seeds 68702–68713 (smoke 68701 separate). Correct group identity
post-hoc matches learned groups to generator by Jaccard >0.5.
Same 120 validation examples and same top candidate for the joint guard
variants. At n=160:
| True coefficient | Joint 1-SE correct accepted | Joint replicated correct accepted | Joint 2-SE correct accepted | Marginal 1-SE correct accepted |
|---|---:|---:|---:|---:|
| 0 (false acceptance) | 3/12 | 2/12 | 0/12 | 0/12 |
| .5 | 3/12 | 2/12 | 0/12 | 1/12 |
| 1 | 8/12 | 7/12 | 3/12 | 3/12 |
| 2 | 12/12 | 12/12 | 9/12 | 4/12 |
| 4 | 12/12 | 12/12 | 11/12 | 5/12 |
| 8 | 12/12 | 12/12 | 11/12 | 4/12 |

At coefficient 2 and n=160, base error 0.823, joint 1-SE 0.143, and
marginal-only 0.605. The mean projected recovered coefficient (incremental
prediction projected onto the true product residual on the independent
test panel) is 1.971. At coefficient 1 and n=400, 10/12 correctly recovered
with one-SE and 9/12 with split replication. At coefficient 0, n=160,
unguarded false acceptance is 12/12. No observed false positives from
two-SE in 12 null datasets does not demonstrate a guaranteed rate.
Small validation sets can fail even strong terms because of rare
co-occurrence distribution and high loss-difference variance. Use both
prediction and structural recovery, not one universal cutoff.
Raw-feature screening can in principle explain private raw terms; it is
deliberately disadvantaged by these genuine group-level generator effects.
This is an additional source-prior benchmark, not an arbitrary weak rule.

## CPT006: correct abstraction rather than fit around a wrong rule

Fresh seeds 68802–68809, separate smoke seed 68801.
Select original two-group representation on previous data, then artificially
swap one known member of each learned group with one random nonmember.
Generator truth is not provided to the learner. Retain the damaged
representation as incumbent. Compare fitting fixed damaged groups,
adding two screened raw features and their polynomial compositions
(guarded), one-group-at-a-time swaps (two rounds, separate 75-example
validation sets), coordinated swaps (top three train-ranked single
swaps per group, their nine combinations and singles, best training
candidate tested on all 150 validation samples), and original learned
undamaged structure as a reference. Search keeps group cardinality fixed.
All methods refit quadratic coefficients on n=160 or 400 observations,
noise SD 1.5. For arbitrary changed membership candidates, the scale prior
in this test is computed from previously available unlabeled reference
rows; this is more costly than CPT004's compact per-term scale summary.
All seeds selected two initial groups; if not, this controlled protocol
reports skip explicitly. No target test data informs edits.

Then freeze the resulting representation and learn a *new* target with
different coefficients and quadratic terms on the same underlying groups,
using 80 examples. No reuse of the first target's fitted coefficients.
At n=160 for first target:
| Representation | First target error | New target after 80 examples | Mean true-group Jaccard | Coefficients |
|---|---:|---:|---:|---:|
| Damaged, no repair | 2.997 | 3.170 | .721 | 6 |
| Add raw residual features | 1.293 | 1.822 | .721 | 13.875 |
| Local swaps | .911 | 1.198 | .897 | 6 |
| Coordinated swaps | .422 | .697 | .949 | 6 |
| Undamaged original learned | .106 | .264 | 1.000 | 6 |

At n=400, coordinated repair entirely restored the learned original groups
in all eight seeds, with first-target error .033 and future80 error .264,
identical to the undamaged reference. Local error .288 and future .622;
raw residual error 1.034 and future 1.886.

Important: the original learned representation happened to match the true
groups at these seeds, and the corruption type and size are deliberately
restricted. Search space favors a simple membership swap; unknown
misspecifications are harder. Comparison of six-coefficient repairs vs
raw augmentation is meaningful for compactness but not equal total search
compute: at n=160, ~535 candidate fits for coordinated, ~1039 for local,
three for raw residual, and one for fixed. Local uses two separate 75-sample
validation tests versus one pooled 150-sample test for coordinated. These
results do not isolate proposal geometry from validation support.
Do not claim the repair is a faster algorithm than raw correction.
The primary improvement is predictive generalization after structural
repair, including future learning, at unchanged active model size.

## Implication for the main research aim

- Maintain candidate abstractions as statistical representations with
  population-scale uncertainty summaries, so unrepresentative small samples
  do not create extreme coefficients.
- Do not rely on an irreversible rejection history: this particular
  context fingerprint is too noisy and useful evidence changes.
- Joint-residual screening can expose weak lower-dimensional compositions
  missed by marginal screens. Confirm support independently.
- Repair a reusable rule when there is evidence for repair; otherwise keep
  genuine private residuals. Test transfer to a novel target, not just the
  fit improvement on the task that drove the edit.
- Next: generalize beyond known quadratic-group families, use explicit
  evidence accumulated in low-dimensional sufficient statistics with
  matched memory sizes, and compare equal-cost structural alternatives.
  The overnight protocol should remain frozen until the independent
  experiments are available; no test seed tuning.
