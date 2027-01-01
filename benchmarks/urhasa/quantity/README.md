# Do the answers tell us what to count and what to do with it?

**All six fits selected a signed sum of two token counts and assigned zero weight to a third token.** An independently learned instruction either preserved the answer or exchanged the two non-tie answers. At new counts of 7–10, applying these rules answered both the base and the reversed question correctly in **576/576** cases. A small standard transformer trained on the same strings got **12/576**. Direct table composition also got **576/576**. The evidence supports factorisation within the stated search space. The writer added an executable list edit and a check on its support, with no gain in accuracy.

[Research brief](output/pdf/Quantity_and_operation.pdf) · [Frozen protocol](PROTOCOL.md) · [Post hoc intervention](FOLLOWUP.md) · [Pair counts](results/pairs.json) · [Scores](results/summary.json) · [Checksums](results/SHA256SUMS) · [New module](../../../san/hasa/urhasa/quantity.py)

1 January 2027 · OpenAI Codex, GPT-6, reasoning setting unavailable · SAN branch **urHASA-quantity-operation**, base urHASA at `a967c68cb57e6477624ccd043f3e7403d3379f17`. H-ASA 0.5.0, SAN contract 0.1. [Protocol commit](https://github.com/jutaipal/self-abstracting-networks/commit/579b0b01d7c52f859d17624fbc0dc9ed6ebcec05) · [scoring lock](https://github.com/jutaipal/self-abstracting-networks/commit/edafc8de7c38563bb5ea8b96356322053001f462) · [primary archive](https://github.com/jutaipal/self-abstracting-networks/commit/21fe171698f8b08941373a56bb4ff89109dccf63) · [intervention archive](https://github.com/jutaipal/self-abstracting-networks/commit/aed45adf398fbc7f7633a0ba2c0b7dca017dd232). New opt-in module only. Existing engine, contract, defaults and main branch unchanged.

## Identification from examples

Each solver gets 1,080 flat integer strings and categorical answers, with no boundary, counts, symbol roles, tie ID, named operation, twin annotation or translation anchors. The generator hides a different alphabet and label permutation in each seed. The following steps describe the hypothesis class, including the structure we supplied.

1. Split the nine-symbol alphabet in all 510 oriented ways, projecting each sequence to two subsequences. Require one example of every combination and no empty part. Two orientations work. Only one supports a three-state action system with an injective singleton instruction. Identical columns in the answer matrix define the anonymous states. The first qualifying singleton supplies coordinates.
2. For each instruction token, compare the answers to an observed suffix and its prefixed version on matching inputs. Require a consistent bijection, observed on all states. The empty suffix is the reference row. Check all observed compounds. Either singleton polarity may be called the identity, since the choice of reference is arbitrary.
3. Search weights in {−1, 0, 1} up to global sign, and six reductions (sum, first, last, min, max and alternating sum). Learn the map from the sign of the reduction to the states. Of 13 × 6 candidates one survives in each seed. This is a discrete, task-informed front end added to SAN. The primitive family, three states, exactness and compositional prior are supplied. The particular reducer, roles, weights, assignment of labels and action tables are learned. There is no MDL ranking or learned neural latent space here.
4. Try identity, list reversal and each symbol transposition on the raw lists. Retain edits observed on the entire training set that induce a consistent permutation. Pass the anonymous action and edit tables to the existing `UrHASA.discover`. Two carrier correspondences survive. They agree on the translated unary functions. Execute the resulting program on the raw list **before** reducing it, checking the training rows. Abstain if no unique factored program survives. Direct composition bypasses edit inference and the entire writer.

In evaluator coordinates the selected score is **s = ±(nX − nY)**. Swapping X and Y changes the sign of every nonzero score and fixes zero. Thus a composition of k exchanges acts by (−1)^k on s, by induction on k, for any finite list in this grammar. This mathematical extrapolation uses the selected program. The test checked the internal margin up to the training orientation on every held-out string. Only its sign was supervised through answers. A monotone rescaling preserving signs, or a saturating comparator, can give identical labels. Absolute magnitude and a unique causal decomposition are **not identifiable**. Requiring counterfactual comparisons cannot establish the ability to name a number.

### What the task withholds

In private notation A,C ask for the more frequent symbol, B,D for the less frequent one. Each of E and F reverses the next instruction. Six observed questions per list are A, B, C, D, EA and FD. The two **primary pairs** are (B, EB) and (C, FC). Neither compound was supplied. Secondary pairs (EA, EEA) and (FD, FFD) test repeated reversals. A tie is a third answer. The same lists carry all queries. A list and its X/Y exchange form one orbit. Model fitting and checkpoint selection ended before test construction.

| Per seed | Counts | Lengths | Profiles | Orbits | Strings |
|---|---|---|---:|---:|---:|
| Train | 1–6 | 16, 20, 24 | 45 | 90 | 1,080 |
| Validation | (1,4), (3,4), (5,5) | 16, 20, 24 | 9 | 36 | 432 |
| Familiar range | (2,2), (2,6), (4,5) | 16, 20, 24 | 9 | 36 | 720 |
| Primary | 7–10 | 20 | 10 | 40 | 800 |
| Longer sequences | 7–10 | 36 | 10 | 40 | 800 |
| Far | 11–17 | 36 | 28 | 112 | 2,240 |

A profile is length and the unordered count pair. The audit excludes overlap of profiles, strings and list orbits under swap and reversal. New20 and new36 intentionally share count pairs at different lengths. Filler frequency also shifts. The study reuses a grammar and correlated prompts. Seeds vary training, layouts and coding, without producing independent tasks. Base and reversed answers share a list. The unit for the randomisation test is a paired seed, never a string or pair.

## Held-out tests

Both answers must be right on a non-tie. Each primary seed has 48 non-tied lists and two pairs per list. The writer got 96/96 in every seed. Standard counts were 0, 0, 4, 1, 0, 7. Exact two-sided sign randomisation over 64 paired exchanges gives **p = 0.03125** under exchangeability. This is the smallest achievable two-sided value here. Other comparisons are descriptive. Totals pool prompts for interpretation, without treating them as independent replicates.

| Counts and length | Pairs | Standard | No positions | Standard + learned prefix | Diverse training¹ | Writer | Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar, 16–24 | 576 | 15 | 0 | 444 | 47 | 576 | 576 |
| 7–10, 20 | 576 | 12 | 12 | 229 | 18 | 576 | 576 |
| 7–10, 36 | 576 | 36 | 12 | 289 | 31 | 576 | 576 |
| 11–17, 36 | 2,016 | 62 | 48 | 854 | 45 | 2,016 | 2,016 |

¹ Exploratory after looking at the primary scores. Substitute ED and FA for half of EA and FD, preserving twins, lists, labels per list in aggregate, update count and validation. New20 base accuracy fell from 229 to 114 of 576, even as both-correct rose from 12 to 18. The data do not establish that broader training cannot work. The loss of original examples is a confound.

**Where did performance fall?** On new20 the standard model answered 229 base questions, 59 novel reversals and 12 complete pairs correctly. On 217 pairs a correct base answer was lost on reversal. Applying the prefix learned from training to the base probabilities instead restores those 217 by construction. This is an intervention on the readout, with no evidence about where the model stores the signal. Removing positions raises base hits to 476 yet retains only 12 complete pairs. The non-tie joint score is stringent. Standard raw accuracy on EB and FC including ties is 35.7%. On the six seen instructions it is 55.8%, versus 81.8% without positions. The writer and direct composition both score 100% across all 27,360 test strings, including ties, double reversals and the new gap of six, and retain this on list reversal.

### Error profile for all ten questions at new20

| Method | Coverage % | Accuracy % | Gap 1 % | Tie % | NLL | Brier | ECE % | Confident error % | Order change % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard |100|47.4|16.3|80.1|1.617|0.765|29.2|10.3|19.4|
| No positions |100|66.3|41.4|92.9|1.268|0.539|20.0|16.6|0|
| Standard + learned prefix |100|55.1|21.6|83.9|1.069|0.582|22.3|7.7|19.2|
| Standard shuffled |100|35.5|18.1|62.3|1.142|0.695|10.2|0|2.8|
| Ridge token counts |100|29.7|49.7|0|1.103|0.670|4.4|0|0|
| Observed questions only |60|60|60|60|0.439|0.267|13.3|0|0|
| No prefix grounding |40|40|40|40|0.659|0.400|20.0|0|0|
| Writer, direct or supplied oracle |100|100|100|100|0|0|0|0|0|

A miss includes abstention. Uniform mass represents an abstention for probability scoring. The decision ECE uses ten equal-width confidence bins. NLL in nats uses a 1e−12 probability floor. Brier sums three squared errors. A confident error is a wrong call with confidence ≥0.9 as a fraction of all calls. Uncertainty AUROC for that event shares the confidence variable with its definition. Prefer the separate all-error AUROC for ranking. Undefined strata are null, with means over defined seeds. The JSON includes per-question and paired scores, flips, gaps, coverage, wrong signs, resistance by gap, severity and tail risks. Continuous response slopes and regression PIT do not apply. Perfect one-hot predictions in a noiseless grammar provide no external calibration guarantee.

## Falsification and implementation

- A world where the prefixes apply only in training combinations reproduces every training and validation answer. It disagrees on every non-tied EB and FC example. The same frozen writer scores zero complete pairs under this counterworld. Extrapolation depends on a reusable-operation assumption.
- In a world answering from the first list token, all three surviving programs select first. Any of the three tokens can receive zero with a corresponding decoding. The strict selector abstains. In the count world a single program survives after quotienting global sign.
- Permute whole answer bundles across training orbits, preserving the paired twins and the six answers within each twin. Validation shuffles independently, with original test truth. The deterministic twin order retains a possible partial cue to polarity. An additional orientation-randomised symbolic control and the original shuffle both yield zero fitting reducers in all six seeds. The shuffled transformer has zero new20 complete pairs. These few nulls check the pipeline and do not estimate a low false-discovery rate.
- With no EA and FD the solver recovers the base operations and abstains on ungrounded tokens. Keeping both twins from half the training orbits gives a unique writer in 6/6 fits. Keeping one random twin per orbit at equal sample count gives 0/6. The direct system still fits 6/6. This is a limitation of requiring observed edits, not mathematical evidence that the task requires twins.

Two independently initialised PyTorch transformer encoder blocks use width 32, four heads, GELU feed-forward 64, no dropout, learned CLS, pad mask, sinusoidal positions, 17,539 trainables and three logits. AdamW, weight decay 0.01, clip norm 1, warm-up two epochs to 0.003, cosine to 5%, 20 epochs, batch 96. Minimum validation NLL selects the epoch. Most selections are late. No scale sweep, pretraining or convergence claim. Ridge uses centered token frequencies in counts, unit penalty, unpenalised intercept and softmax of one-hot regression outputs. Its additive score lacks token × instruction interaction.

One CPU thread per process. Mean fit time across seeds 11.90 s standard, 10.84 s without positions, 12.46 s shuffled, 0.22 s for the exact writer. Peak process RSS across the runs was 303 MiB in the main network process and 42.5 MiB for symbolic discovery, including imports and prior fits. These are pilot observations on one host. Exact split search is exponential and capped at 10 tokens, reducer at 6 payload tokens. No resource-efficiency claim at scale.

### Reproduction and archive

Python 3.12.16, NumPy 2.3.5, PyTorch 2.7.1+cpu, ReportLab 4.4.10 for the PDF. From the root of a fresh checkout with SAN dependencies installed, use the following. Replay rewrites local results including time and memory measurements. Verify the archive first. The selected checkpoint for seed 86401 reproduced every curve value and the state hash `ca0f9ec476c61369336dda33ae535d21808e5ff71a80fc9716cb317ddafcdb8e`.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd benchmarks/urhasa/quantity
nohup sha256sum -c results/SHA256SUMS > audit.log 2>&1
nohup python weights.py > weights.log 2>&1
nohup python -m unittest -v test_quantity.py > tests.log 2>&1
nohup bash replay.sh > replay.log 2>&1
nohup python brief.py > brief.log 2>&1
```

For inference only, use `nohup python weights.py --restore /tmp/quantity-models` followed by `nohup python evaluate.py /tmp/quantity-models`. Prefixes 86401–86406 select seeds. Each `_program.json` stores exact roles, weights, sign decoder, edit and action tables, alternatives and controls. Each `_metrics.json` supplies the private grammar, translations, audits and complete scores. Each `_raw.npz` stores arrays indexed by panel, method and optional suffix `_reversed` in list-major ASK order. Reconstruct strings with `terrain.rows(seed,panel)`. The signed margins are `panel_internal`. Selected parameters are in `_weights.npz`, intervention probabilities in `_intervention.npz`, and histories and state hashes in the corresponding method JSON. Tests recompute every primary metric. [check.py](check.py) independently audits the follow-up and exports integer counts.

### Frontier and limits

[urHASA branch](https://github.com/jutaipal/self-abstracting-networks/tree/urHASA) supplies [finite correspondence](../discovery/README.md) and [incomplete evidence](../noise/README.md). The [reasoning_helper pilot](https://github.com/jutaipal/reasoning_helper/tree/f916a34791f4a63e34fc4b22fa6e44b5e4b5725c/experiments/contrast_readouts) motivates the polarity test. That frozen model was never fitted or probed in this experiment. The benchmark concerns synthetic categorical comparison. No inference about large language models, connectomes, PWM500 or absolute counting follows directly.

| Status and goal | Where the test stopped | Evidence and clue | Replacement trigger / likely unlock |
|---|---|---|---|
| DISPROVEN here • writer required for accuracy | Composition | Direct tables match every prediction | Require disjoint action vocabularies and evidence that transfer beats direct tables |
| DISPROVEN here • positions explain all failures | Reversal | 476 base hits, 12 joint hits without positions | Revisit under independently sampled grammars and matched validation quality |
| DEFERRED • learn from sparse crossings | Exact edits | One twin per orbit breaks the bridge | Use incomplete-evidence discovery and report abstentions against decoys |
| DEFERRED • identify magnitude | Sign supervision | Every sign-preserving compression gives the same answers | Query distances or thresholds and test unseen offsets |

## Future directions

1. **Existing data, assumed utility.** Freeze the operator hypothesis and evaluate matched more/less prompts in the sibling assay with new symbols, templates and lengths. Require paired gains on held-out templates. A separate PWM500 transfer track remains untested.
2. **Acquisition, assumed utility.** Buy the first observed counterexample distinguishing prefix reuse from memorising compounds. At equal cost compare additional polarities, additional count gaps and duplicate layouts. With more data vary operation arity and list order independently.
3. **Exploration, assumed utility.** Add an explicit exchange-equivariant head to the small encoder, priced against direct tables. Keep it only if a fresh grammar improves both joint transfer and calibrated errors.
4. **Open theory.** Characterise which sparse observation graphs identify the action up to simultaneous relabelling. Reject a uniqueness claim whenever two feasible programs disagree on an unobserved expression.
