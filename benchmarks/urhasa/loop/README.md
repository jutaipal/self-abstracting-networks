# How much can one label teach a graph that remembers a rule?

**One clean label identified the sign of a specified rule. With two possible rules and both signs unknown, one example gave 74.7% query accuracy. A deliberately chosen second example raised that to 100%.** The same two rules could also be extracted after ordinary training. Most of the advantage came from knowing which abstractions to consider.

[Research brief](output/pdf/One_example_and_a_fixed_graph.pdf) · [Primary protocol](PROTOCOL.md) · [Transfer plan](TRANSFER.md) · [Exploratory tests](FOLLOWUP.md) · [Replica plan](REPLICA.md) · [Training summary](results/summary.json) · [Transfer](results/transfer.json) · [Second query](results/probe.json) · [One active query](results/one.json) · [Replica runs](results/replica.json) · [Data integrity](results/SHA256SUMS)

1 January 2027 · OpenAI Codex, GPT-6, reasoning setting unavailable · SAN research branch **urHASA-training-loop**, parent 7dc34b3 on urHASA-quantity-operation. H-ASA 0.5.0, SAN contract 0.1. New opt-in benchmark only. No change to existing APIs, defaults or main.
[Initial lock](https://github.com/jutaipal/self-abstracting-networks/commit/c4171bd20de8ad501945d36923515bcd7bbb4f25) · [Frozen fits](https://github.com/jutaipal/self-abstracting-networks/commit/9359770b69458d7bcfa976a17d52374863676ae7) · [Primary evidence](https://github.com/jutaipal/self-abstracting-networks/commit/32fc79516cf9e9753cc8957ae3222e45a736a107) · [Independent replicas](https://github.com/jutaipal/self-abstracting-networks/commit/4f358347a52b6deee6bd659bcf6f0c1b0a6d710f) · [Active identification](https://github.com/jutaipal/self-abstracting-networks/commit/352af30fdb9d9ec26abb91da178c598cab03ff0a).

## What entered the training loop

Each deployed network has **277 trainable parameters**. With z = (x,1), the prediction is a linear skip plus four weighted products of three affine projections of z. Input dimension is 20. The graph can already represent both target pairs and their nested interactions. The experiment changes how the weights are found. The saved dictionary and the search machinery are external training resources. There is no increase in deployed width, number of factors or parameter count.

1. Train for 20 full-batch steps on 256 examples. Twice during training, call [SemanticComposer.compose_numeric](../../../san/visionary/semantic_composer.py) on 1,024 fresh examples with the current graph as baseline. Its numerical injector proposes input supports. Pass stored pairs alongside the inputs on the next round. Reuse the selected operands from supported SC product and gate terms. SC's coefficients are discarded.
2. Compute mean residuals at every observed sign combination of the proposed support. Threshold at their unweighted cell mean. The [urH-ASA writer](../../../san/hasa/urhasa/writer.py) searches for a program of at most three operations using product and negation on a two-element carrier. Require complete evidence and an exact translation using every port once. Initialise the projections of up to two low-variance available slots with the selected input coordinates and identity constants. Fit their amplitudes from discovery residuals. A constant rail can subsequently learn a context effect. Discovering the operation vocabulary from nothing is outside this experiment.
3. On 384 independent evidence cases measure residual times oriented candidate features jointly with the 20 original input directions. Estimate the covariance of the mean. Use either an isotropic matrix with matching trace or an 80% empirical and 20% isotropic mixture. Score coordinate j by (Pμ)ⱼ / √Pⱼⱼ for precision P. Subtract the upper 95% quantile of the maximum absolute score over 255 centred random sign flips. Only positive excess qualifies. These are approximate support screens. They neither shrink the deployed weights nor confer formal false-discovery guarantees.
4. Test the entire edit bundle once on 512 new confirmation cases. Keep it when n/2 times log₂(MSE before / MSE after) exceeds a heuristic charge for slot, support, amplitude, round and proposal count. The charge is 2 + 5k + 8 per k-input edit plus log₂(2m/0.05) for m candidates. This is a complexity penalty, not a lossless encoding of the fitted weights. Otherwise restore the exact checkpoint. Follow each round by 30 more AdamW steps on all examples seen so far. Confirmation cases become training cases only after the decision. Gradient paths remain live through all installed projections. The discrete discovery step is outside autograd.
5. Save the original accepted supports separately. They can be retrieved even when the final projections drift. On the masked problem the average displacement norm of an edited projection block in the first post-edit gradient phase was 0.784. Freezing the installed rails reduced this to zero and worsened mean shifted error. The loop never needed to grow. It tests replacement of available slots, leaving compression by merging equivalent subgraphs for future work.

## Main graph test

Eight paired seeds 73101–73108. The [generator](terrain.py) permutes coordinates. Let a and b be two hidden sign products. The clean response is 1.45x₀ − 0.95x₁ + a(1.90 + 1.25x₆) + b(1.55 − 0.95x₇). Two noisy proxies agree with one pair's inputs 85% in training and 20% under shift. A high-noise stratum moves from 12% to 35% prevalence. Gaussian noise SD is 0.42 or 2.1. The two controls are a sum of dense nonlinear projections and a permutation of the noisy masked labels within noise strata. Inputs are distinct across partitions in each seed. Variants share splits and initialisation. The pilot reuses one family across seeds.

Every arm receives 4,096 training examples in the same order. AdamW uses LR 0.018, zero weight decay, gradient clipping at 5 and phase resets. The longer control doubles each phase. A separate 384-case calibration batch estimates residual scale and a nominal 90% interval. Tests use 1,024 independent familiar cases and 1,536 shifted cases per seed. The primary endpoint is shifted RMSE against clean truth. Probabilistic diagnostics use observed noisy responses. Errors above two response units count as catastrophic.

| Method | Familiar RMSE | Shift RMSE | High-noise RMSE | Shift q99 absolute error | Catastrophic % | Noisy NLL | 90% coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, 80 updates |0.400|0.623|0.763|1.804|0.76|2.063|74.2%|
| Ordinary, 160 updates |0.261|0.375|0.511|1.155|0.01|1.970|75.1%|
| SC + writer + oval |0.245|0.365|0.465|1.041|0.03|2.028|74.1%|
| Sphere or no noise gate |0.245|0.365|0.465|1.041|0.03|2.028|74.1%|
| Direct compiler or no reuse |0.245|0.365|0.465|1.041|0.03|2.028|74.1%|
| Random supports |0.400|0.623|0.763|1.804|0.76|2.063|74.2%|
| Freeze edited projections |0.390|0.489|0.493|1.056|0.29|2.007|75.1%|

The primary difference was 0.258 RMSE, **41.4% lower**, eight wins in eight paired seeds. Two-sided sign randomisation across all 256 exchanges gives p = 0.0078125 under paired exchangeability. Relative to twice the gradient training the difference was 0.010, four wins out of eight, exploratory p = 0.78125. The longer run had better noisy-label NLL. The nominal 90% interval covered only 36.4% of shifted high-noise cases with the full loop. Improved mean error did not fix uncertainty under shift. The other comparisons are descriptive.

**What actually changed?** All eight full runs accepted both correct pairs during the first revision. None accepted additional operations on the next round. Both ordinary and revised models recovered all four leading interactions by exact expansion of the final graph on binary inputs. Root-mean-square coefficient error on the nested interactions averaged 0.060 versus 0.026 respectively, and 0.017 for longer training. The controls show no incremental accuracy benefit from learned translation over a hand product compiler, retaining old terms in the second discovery round, or the choice of noise geometry. The dense control averaged 0.609 shifted RMSE across all tested arms. Shuffled targets admitted zero edits but ordinary updates still fitted noise, giving 1.253 RMSE relative to the zero signal.

### Independent replicas and costs

A follow-up on seeds 73201–73208 estimated uncertainty from **eight independently initialised graphs trained on disjoint shards**, with each graph measured on its own fresh evidence shard. Use their mean projection covariance and all 256 centred sign flips. The decision loop and deployed graph are unchanged. The masked shifted RMSE was 0.565 ordinary and 0.324 for each of no gate, sphere and oval. Both noise gates accepted two supports on every run. No shuffled edit passed. The extra replica bank cost 0.86 s on average on the masked data and was shared by both screens. The covariance estimate has rank at most seven before regularisation.

One CPU thread. Main masked mean times were 0.271 s for the full loop, 0.466 s for ordinary and 0.434 s for longer training. Ordinary ran first and incurred framework startup. These are descriptive timings, not a fair speed comparison. Peak training process RSS was 293.5 MiB including framework imports. The deployed graphs cost the same per input. Search, probe examples, replica models, the external dictionary and prior calibration have additional costs.

## Does a related abstraction give one-shot learning?

Use the frozen pair library to predict new signed binary tasks on input rows excluded from all source partitions. The two saved pair functions also matched the strongest two pair terms extracted from ordinary weights in 8/8 seeds. Target identity is either supplied (named) or hidden (anonymous). Its sign is random. With k support observations, [transfer.py](transfer.py) averages predictions over the candidate routes and signs, assuming a 10% label-flip probability. The cold baseline has no learned library and uses the same algorithm with all 190 input pairs. Shuffling permutes the input coordinates in the saved library. All tested source runs recovered both designated supports, so library coverage is 100% in this family. When the needed route is absent, results fall to chance.

[Red Plenty](../../../san/hasa/red_plenty.py) fits its blending weight and temperature on independent calibration episodes. It receives predictions from the all-pairs search and the memory prior, grouping by route. At each seed and support budget there are 48 separate calibration tasks with 32 labelled queries each. The learner sees only k labelled support cases on each of 96 independent evaluation episodes, followed by 32 clean queries. No calibration query belongs to a test task. Across eight seeds this gives 768 evaluation tasks and 24,576 correlated queries per condition. Only the support labels are corrupted. Zero-shot accuracy and tied scores receive half credit. These are new signed tasks on known mechanisms, not discovery of a new operation in one observation.

| Clean support labels | Named + Red Plenty | Anonymous, direct | Anonymous + Red Plenty | Shuffled + Red Plenty | All 190 pairs |
|---:|---:|---:|---:|---:|---:|
|0|50%|50%|50%|50%|50%|
|1|100%|74.8%|74.7%|50.5%|52.6%|
|2|100%|86.8%|86.8%|50.0%|54.0%|
|4|100%|96.7%|96.9%|50.5%|57.8%|
|8|100%|99.9%|99.9%|50.3%|78.0%|
|1 with 15% flips|84.2%|67.1%|67.0%|50.5%|51.8%|

**One label supplies at most one bit.** If a specified nonzero sign-valued rule h is correct up to sign, the unknown sign equals y times h(x). With two rules and two signs, both rules still have one compatible orientation after observing the first label. On independent balanced inputs the two remaining hypotheses agree half the time. Symmetry gives expected accuracy ½ × 1 + ½ × ½ = ¾. With flip probability ε, the corresponding one-label expectation is ¾ − ε/2. The experiment closely tracks these bounds.

### Actively choosing the question

On fresh inputs, the first 32 unlabelled candidates offered a discriminating example for every episode. Results below are exploratory and reuse the same follow-up inputs across different target assumptions.

| Unknowns | Query budget | Random | Chosen at disagreement |
|---|---:|---:|---:|
| Rule only, both original signs retained | 1 | 371/768 identified | 768/768 identified |
| Rule and sign, clean labels | 2 | 87.5% query accuracy | 100% query accuracy |
| Rule and sign, 15% label flips | 2 | 77.4% query accuracy | 86.3% query accuracy |

With both signs fixed, a single disagreement identifies the rule. With the sign free, orient both rules on the first example and ask where they now disagree. The exact observation law is essential. Under 15% noise, every chosen pair of labels still appeared uniquely compatible with one rule, yet accuracy was only 86.3%. Apparent uniqueness under a noiseless interpretation can be misleading.

**What Red Plenty contributed.** Direct reuse already gave 100% on clean named one-shot tasks and 74.8% on anonymous ones. In the exploratory stress test with eight support examples, the named hint was valid on half of calibration and test tasks. Blending achieved 88.7% versus 75.2% from the hint and 79.7% from cold search. With consistently irrelevant hints, the mean prior weight was 0.0125 and accuracy 79.2%. When the hint changed from always reliable during calibration to always wrong at test, accuracy fell to 50.4% versus 79.2% cold. One support label cannot check its own correctness or establish the trustworthiness of a new family.

## Reproducibility

Use Python 3.12.16, PyTorch 2.7.1+cpu, NumPy 2.3.5, pytest 8 and the SAN dependencies. For the brief use ReportLab 4.4.10 and Liberation Sans. Execute replay in a clean disposable checkout as it rewrites timing and output files.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd benchmarks/urhasa/loop
nohup sha256sum -c results/SHA256SUMS > integrity.log 2>&1
nohup python -m unittest -v test_loop > tests.log 2>&1
nohup bash replay.sh > replay.log 2>&1
nohup python brief.py > brief.log 2>&1
```

Primary seed 73101 reproduced all weights, decisions, losses and gradient traces in all nine arms. Six local tests and 44 existing urH-ASA, SC and Red Plenty tests passed. The exact expansion independently reconstructs the graph's output. Tests check future-batch exclusion, gradients through a new slot, all main predictions, sign-table round trips and active episode separation.

In [results](results), each world and seed has JSON traces including the codebook, attempted and accepted supports, residual tables, covariance, thresholds, costs, checkpoint hashes and gradients, plus NPZ arrays for all fitted weights. `*_pred.npz` holds test predictions. [scores.json](results/scores.json) gives per-seed diagnostics. [transfer.json](results/transfer.json) contains calibration parameters and prior comparisons. Transfer and probe NPZs preserve input IDs, targets, corruptions, choice indices, logits or probabilities. Replica NPZs preserve evidence residuals and predictions. Calibrated predictions can be reconstructed from the recorded parameters and the deterministic input IDs. Wall times include imports only where timed. Stronger independent tasks are needed for population claims.

## Related work and next tests

This experiment connects SAN's [finite writer](../discovery/README.md), [numerical composition](../../../san/visionary/semantic_composer.py), [prior mixer](../../../san/hasa/red_plenty.py) and [earlier functional noise loop](https://github.com/jutaipal/self-abstracting-networks/tree/69fc5224fecd2c2bae9e2809b36edae22f4fdc34/benchmarks/functional_hypersphere). [Counting](../induction/README.md) explored changes to the primitive vocabulary. Here the primitive set is fixed. No large language model or PWM500 transfer was tested in this pilot.

| Goal and status | Where the result stops | Evidence | Next discriminating test |
|---|---|---|---|
| DISPROVEN here • Red Plenty needed for clean one-shot reuse | Role binding | Direct reuse tied the mixer | Shift prior reliability gradually and test early warning |
| DISPROVEN here • oval gate essential | Support selection | Unfiltered and spherical methods tied it twice | Require net gain on a new weak-effect family after pricing replica compute |
| DEFERRED • incremental benefit of urH-ASA | Small parity language | Direct product compiler tied the writer | Hold out a new operation family and compare at equal search budget |
| DEFERRED • true compression-funded growth | Four-slot cap | Two supports fitted without merging | Force a fifth operation and require a reversible merge to free space |

1. **Existing data, assumed utility.** Transfer to a blinded PWM500 mechanism grouping and separate weak-effect recovery from aggregate accuracy.
2. **Active acquisition, observed here.** Choose disagreements instead of repeated labels when the two alternatives are credible. With noisy supports compare repeated measurements against informative new contexts.
3. **Exploration, assumed utility.** Give the writer a small binding budget across unseen operator families. Reject additional machinery unless it beats direct extraction after costs.
4. **Open problem.** Separate novel observations from stale priors with an independent reliable measurement. Without that evidence a wrong sign on one example is indistinguishable from a true polarity reversal.
