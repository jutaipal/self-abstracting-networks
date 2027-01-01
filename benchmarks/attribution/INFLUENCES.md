# What did the reasoning helper change, and where did SAN’s ideas come from?

1 January 2027 · OpenAI Codex (GPT-6) · [Input revision](https://github.com/jutaipal/self-abstracting-networks/tree/4fee2568848df02bee7bc1da2f95af6230e2af75) · [Measurements](https://github.com/jutaipal/self-abstracting-networks/tree/c21b205cdd34fd019118fe170cbaaf0f30806158/benchmarks/attribution) · [Research request](https://github.com/jutaipal/self-abstracting-networks/blob/d6089592679d9404857756258baeeee9243aadc6/prompts/2027-01-01-san-reasoning-and-influences.md)

[Three-page brief](SAN_influences.pdf) · [68 references, individual design decisions and all evidence files](REFERENCE_MAP.md) · [Numerical results](influences.json) · [Contributor roles](INDEX.md)

**The clearest contribution of the reasoning helper was changing when SAN is allowed to discard an idea.** It helped turn a concern about missing weak signals into a concrete rule. Keep rejected candidates available, test combinations, then use fresh evidence to decide which to accept. The optional adviser added no predictive gain on this small paired test. A general improvement in the reasoning of language models remains unestablished.

**The problem came from the laboratory.** The strongest documented technical inheritance was Autoseed. Minimum description length (MDL) was the most widely reused selection principle under the broader reading. The music thread is the richest surviving record of transfers between fields. The historical role of each source matters more than a one-place difference in its rank.

## How the ideas travelled

**The objective came before the language.** [Jussi Taipale’s account](https://github.com/jutaipal/self-abstracting-networks/blob/5422146a6c2cc5e8b8093b2a660762b1e1a5e470/prompts/2027-01-01-san-objective-and-method.md#L7-L15) dates the group’s work on the gene regulatory code to 2003. Biophysical measurements and end-to-end networks gave different answers. As the [20 December prompt](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-20-matrix-feature-revision/README.md#L7-L9) explains, a learner could refine the strongest features while losing weaker ones. The goal was a model that retained both kinds of information. In later vocabulary, **composition (SC) was the objective and adversarial self-abstraction (ASA) was the means**. The mathematical account of graphs and algorithms developed later. The 2003 date belongs to the research programme.

**How to find distinct features.** Taipale [explicitly credits work with Esko Ukkonen](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L340) on string algorithms. [Nitta, Jolma, Yin and colleagues (2015)](https://doi.org/10.7554/eLife.04837) document Autoseed and list its scripts in [Supplementary file 3](https://doi.org/10.7554/eLife.04837.035). The collaboration is significant even though the specific link to Ukkonen’s 1992 paper appears in a later account. The same search idea resurfaces in requests about [inference](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-29-inference-time-self-abstraction.md#L12), [music](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L504-L515) and [successive layers in mutual information space](https://github.com/jutaipal/self-abstracting-networks/blob/33b7adc0d275ccbe1d16a2f2c9494f26e6cbdcad/docs/prompt_archives/priority_4_visionary_creativity_primitives.md#L461-L478). This repeated, explicit reuse explains the large weight.

**How to choose between explanations.** In the [2 December rewiring exchange](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-02-neural-network-rewiring/README.md#L13-L34), Taipale imagined a dreaming network inspecting its own wiring, proposed competing circuits with common inputs and outputs, and invoked MDL. [ChatGPT supplied](https://github.com/jutaipal/self-abstracting-networks/blob/b9f8ff49d700e5d072b9cf085e2a6dfc306849ce/benchmarks/attribution/RECOVERY.md#L15) a frozen circuit, Gaussian probes, low-rank candidates and a two-part score. [Rissanen (1978)](https://www.sciencedirect.com/science/article/pii/0005109878900055) indexes the MDL tradition. The conversation establishes use of the idea. It cannot establish which text taught it. These prompts and the [early reachability investigation](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-17-reachability-transfer-homology/README.md#L1-L21) predate the [archived helper history](https://github.com/jutaipal/reasoning_helper/blob/7b665a4a78dac0307ae3540dfc7856e5f68118f0/review/TEMPORAL_REVIEW.md#L1-L4).

**What to do when the models disagree.** Sutton’s *Bitter Lesson* appears as a [challenge to answer](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-20-matrix-feature-revision/README.md#L7). The [first ASA request](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/priority_1_adversarial_self_abstractor.md#L687-L703) starts from genint and motifscan. Taipale asked a learned model to expose omissions in an interpretable one and use the discrepancies to guide revision. Gemini in Antigravity implemented the first [ASA loop](https://github.com/jutaipal/self-abstracting-networks/commit/7fdb581b224987765bfa9db109ca3d4eada1715b). The [subsequent theoretical review](https://github.com/jutaipal/self-abstracting-networks/blob/c4770200e6c22cce4261de4593288f068fcb357a/experiments/build_hasa_theory_pdf.py#L309-L322) connects this to adversarial learning. There is insufficient evidence to call the GAN paper the source of the original request.

**Why music mattered.** Taipale [compared local and whole-piece judgements](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L980) to variant effects and total expression and proposed [DeepLIFT](https://proceedings.mlr.press/v70/shrikumar17a.html) (Shrikumar, Greenside and Kundaje). He then [asked for the method back in ASA](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1005), where it became an [optional feature proposer](https://github.com/jutaipal/self-abstracting-networks/blob/0d91585365b0196f247ecb78026a8da0d43dd094/san/asa/deeplift_proposer.py#L1-L16). A second path runs from [nesting Malmsteen’s playing within Moore’s](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1040) to the [general SemanticComposer interface](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L2230-L2245) implemented by Gemini. A third reverses that construction into few-shot learning via [Francis Spufford’s Red Plenty](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1060), [Leonid Kantorovich](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1112) and [shadow prices](https://github.com/jutaipal/self-abstracting-networks/blob/82371f1e84506e475fd33e22ea5fb77fc657f98b/signed_recursive_autoseed/THEORY_MODIFIED_RED_PLENTY_FEW_SHOT.md#L7-L15). A short reference can change the question entirely.

## What the helper contributed

The [early design note](https://github.com/jutaipal/reasoning_helper/blob/bfaf412ed7d92b14e29b4ddf10ddaaf4c23ea176/REASONING_LAYERS.md#L5-L7) names Green and Swets on signal detection, Johnson-Laird on mental models, Wason and Klayman and Ha on testing hypotheses, Evans and Stanovich on dual processes, and Lampinen et al. and Eisape et al. on model errors. Signal detection gives the closest explanation of the design. An early miss can remove a possibility from every later stage. An early false lead mostly costs the price of checking it. The helper translated that asymmetry into a policy for agents. Its list of intellectual sources does not distinguish their relative causal contributions.

| Path | What the evidence supports |
|---|---|
| Helper to early SAN | A [22 December pilot](https://github.com/jutaipal/self-abstracting-networks/blob/0e4c6f163c9ebd398a680d3e9f69e32ad6b8c0b9/theory/experiments/aggressive_ick/README.md#L5-L22) explicitly adopted broad proposal and separate testing. Over 100 seeds, [archived MSE](https://github.com/jutaipal/self-abstracting-networks/blob/0e4c6f163c9ebd398a680d3e9f69e32ad6b8c0b9/theory/experiments/aggressive_ick/README.md#L27-L40) improved from 0.01257 to 0.00633 for shared rules with exceptions and worsened from 0.02760 to 0.03082 for rare exceptions. A shared batch artefact defeated verification. These are earlier reported results. |
| Helper to the peeler | [Taipale had already asked](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1586) whether early false positives could be useful. A [review relayed as Astra’s](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1795-L1809) explicitly brought in the helper. The [resulting implementation](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/docs/TOPOLOGICAL_PEELER_ASTRA_AUDIT.md#L5-L22) kept a dormant pool and checked interactions on separate data. The original reviewer turn is missing. The implementation has an Antigravity Git identity. |
| Helper to the controller | [Mission command](https://github.com/jutaipal/self-abstracting-networks/blob/33b7adc0d275ccbe1d16a2f2c9494f26e6cbdcad/docs/prompt_archives/priority_2_autoseed_graph_layer_cake.md#L372-L376) supplied the delegation rule. [Gemini’s outer architecture](https://github.com/jutaipal/self-abstracting-networks/blob/8bc3e7199d4b29a1568319db75168bfc95168050/san/hasa/orchestrator.py#L6-L13) and [the router](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/hasa/router.py#L36-L63) use the helper’s maturity check to decide when to stop. A separate [30 December request](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-30-san-unified-architecture.md#L242) added the optional session adviser tested below. |
| Helper to mathematics | The [helper’s trade-off test](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/TRADEOFFS.md#L8-L14) based on Gordan’s alternative reappears explicitly in the [experimental direction code](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/hasa/experimental_direction.py#L546-L551). It asks whether a small step can improve both criteria to first order. This use lies outside the weighted combinations. |
| SAN and Taipale to the helper | [F45](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/PROMPTS_F45.md#L6-L10) came from repeated concerns that R² hides rare failures. [F46](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/PROMPTS_F46.md#L6-L12) grew from Autoseed background subtraction. [F47](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/PROMPTS_F47.md#L6-L8) came from Taipale’s request to maximise information per human judgement. A rule later found in the helper can be a record of what SAN taught it. |

The helper’s strongest evidence of usefulness is its role in transmitting an idea across experiments and making it testable. The record cannot determine whether the team would have implemented the same rule without it.

## Weighting the sources

I used the [earlier urH-ASA decomposition and SC reconstruction](IDEA_BASIS.md) without changing the target. It covers 15 research directions, 117 active records out of 142 and 88 required combinations of actions and destinations. The four equally short detailed dictionaries each cost **3,251 variable bits** with the previous subset code. The target is a list of capabilities. The code does not reconstruct the entire SAN repository. This is a different denominator from the 1,591-bit contributor analysis.

For each selected entry, I divided its cost equally among the **distinct** upstream sources I could trace in its records. If there was no identified source, the entire cost stayed unassigned. Averaging these totals over all four optima gave the same weight for every source in each solution. This equals the Shapley allocation for a fixed coverage game in which any one linked source covers that entry’s cost. Complementary influences could work differently. **The links are human-readable judgements I made from the evidence. The solver did not discover historical causation.**

The [link table](influence_links.tsv) gives the specific reason and evidence for each assignment. The inclusive column accepts two looser technical matches. The documented column drops them. Shares use the full 3,251 bits. The last two columns give alternative equal weights to each of the 88 combinations or to each of 24 linked sequences of design decisions, splitting shared credit within each unit. They show how much the ranking depends on counting research steps separately.

| Source or example | Inclusive bits | Share | Documented bits | Combinations | Decision sequences |
|---|---:|---:|---:|---:|---:|
| Minimum description length | 179.5 | 5.52% | 104.5 | 4.50 | 3.50 |
| Human learning and dreaming | 172.0 | 5.29% | 150.0 | 5.00 | 2.00 |
| Autoseed and string algorithms | 143.7 | 4.42% | 143.7 | 2.83 | 1.83 |
| Regulatory measurements and learned models | 128.8 | 3.96% | 128.8 | 3.00 | 1.17 |
| Reasoning helper | 122.0 | 3.75% | 122.0 | 2.50 | 1.50 |
| Guitar nesting, Malmsteen and Moore | 98.7 | 3.03% | 98.7 | 2.33 | 1.33 |
| Genint, motifscan and motifteach | 75.5 | 2.32% | 75.5 | 2.00 | 1.50 |
| DeepLIFT | 73.7 | 2.27% | 73.7 | 1.67 | 0.33 |
| Family discussions of axioms and search | 70.0 | 2.15% | 70.0 | 2.00 | 1.00 |
| Mission command | 60.0 | 1.85% | 60.0 | 1.50 | 0.50 |
| Information and channel theory | 49.5 | 1.52% | 49.5 | 1.00 | 0.50 |
| Holm sequential testing | 47.0 | 1.45% | 47.0 | 1.00 | 1.00 |
| Heaps’ law | 45.0 | 1.38% | 45.0 | 1.00 | 1.00 |
| Kintsugi | 40.0 | 1.23% | 40.0 | 1.00 | 1.00 |
| The earlier graph–math writer | 35.0 | 1.08% | 35.0 | 1.00 | 1.00 |
| Repertoire contrasts, Mozart, Vivaldi and Dig Dug | 28.7 | 0.88% | 28.7 | 0.67 | 0.33 |
| Hasse ordering | 28.0 | 0.86% | 28.0 | 1.00 | 1.00 |
| Kolmogorov complexity | 28.0 | 0.86% | 28.0 | 1.00 | 0.50 |
| Rafi et al. on homology leakage | 28.0 | 0.86% | 28.0 | 1.00 | 1.00 |
| Perceptual testing | 28.0 | 0.86% | 28.0 | 1.00 | 1.00 |
| Sutton’s Bitter Lesson | 16.7 | 0.51% | 16.7 | 0.33 | 0.33 |
| Kantorovich planning | 11.7 | 0.36% | 11.7 | 0.33 | 0.33 |
| Spufford’s Red Plenty | 11.7 | 0.36% | 11.7 | 0.33 | 0.33 |
| No specific upstream source coded | 1,730.0 | 53.21% | 1,827.0 | 50.00 | — |

**Sensitivity.** With only documented links, the human learning analogy leads overall (150 bits), and Autoseed leads published methods (143.7). The broader reading adds 75 bits for polynomial dictionaries to MDL and 22 for wake–sleep to cognition. This puts MDL first. Counting combinations equally favours cognition. Grouping repeated decisions favours MDL. A single universal winner would overstate the evidence.

**Example.** The helper receives 51 bits for the review and 51 for the implementation of the peeler, plus half of 40 for the controller shared with mission command. This gives **122 bits (3.75%)**. Counting that review and implementation once is why the helper has only 1.5 decision sequences. It is sensible to credit the source for transmission and also credit the people who asked, reviewed and implemented it. Their percentages answer separate questions and cannot be added.

**Individual works.** The [reference catalogue](REFERENCE_MAP.md) scores 68 entries from the [H-ASA review](https://github.com/jutaipal/self-abstracting-networks/blob/c4770200e6c22cce4261de4593288f068fcb357a/experiments/build_hasa_theory_pdf.py#L525-L555), [helper](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/REFERENCES.md#L5-L48), [experimental science bibliography](https://github.com/jutaipal/reasoning_helper/blob/bc7cc70a7becf1b80743584f4596a7b443268d07/THEORY_OF_EXPERIMENTAL_SCIENCE.md#L209-L217) and three additional references connected to prompts. Eleven have a prompt or explicit account invoking the work or method (3), 28 a named application or design rationale (2), 22 context or later comparison (1) and seven only a bibliographic entry here (0). These are evidence categories. I used one work to index each linked tradition, assigning **634.3 bits (19.51%)** to those anchors. I did not pass the helper’s 122 bits recursively to its references. A zero-bit work can still be well evidenced outside this narrow target. That applies to Gordan’s alternative. The 50 unlinked combinations are an open problem in provenance. Missing attribution cannot establish originality.

**Where the evidence survives.** Separately, I divided each entry’s cost across its distinct supporting files after collapsing identical contents, giving 125 blobs for 127 locators. The [music and visual-art archive](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md) leads with 580.75 bits (17.86%) and is the sole listed evidence for nine mandatory options. The [early recovery report](https://github.com/jutaipal/self-abstracting-networks/blob/b9f8ff49d700e5d072b9cf085e2a6dfc306849ce/benchmarks/attribution/RECOVERY.md) carries 239.67 bits, and the [reachability thread](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-17-reachability-transfer-homology/README.md) 113.67. A long archive can record other people’s work. [File weights](REFERENCE_MAP.md#documentary-sources) measure documentary dependence.

## Does the helper work?

### 1. Does adding the session adviser improve prediction?

I ran **600 sessions** through the unmodified SAN engine. The five arms shared the same data and caps per problem. The ordinary no-adviser session is the primary baseline. The comparison includes a silent adviser that returns no advice, an arm starting with order 2 and warp 2, and the supplied AlgorithmicAdviser. The first five numeric columns give mean test RMSE. The last four give the helper’s mean test negative log likelihood in bits, 90% interval coverage, frequency of absolute errors above 1.5 and 99th percentile absolute error.

| Problem | Native | Helper | Silent | Wide | Algorithmic | NLL | Coverage | Errors > 1.5 | q99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear | 1.007 | 1.007 | 1.007 | 1.007 | 1.007 | 2.059 | 90.1% | 13.95% | 2.506 |
| Correlated contrast | 0.452 | 0.452 | 1.493 | 0.452 | 0.452 | 0.906 | 89.3% | 0.16% | 1.154 |
| Pair product | 0.451 | 0.451 | 2.050 | 0.451 | 0.451 | 0.900 | 90.1% | 0.09% | 1.163 |
| Rare conjunction | 0.454 | 0.454 | 1.011 | 0.453 | 0.453 | 0.911 | 90.0% | 0.04% | 1.131 |
| Three-way parity | 2.054 | 2.054 | 2.054 | 2.054 | 0.459 | 3.086 | 99.8% | 85.95% | 3.090 |
| Shuffled product | 2.048 | 2.048 | 2.048 | 2.048 | 2.048 | 3.082 | 99.9% | 85.96% | 3.053 |

**All 120 pairs of native and helper test prediction vectors matched byte for byte.** The helper tested 85.13 candidates on average, against 78.42 for native (+8.6%). Mean session CPU time was 0.193 versus 0.141 seconds on this host. Timings are descriptive. Both identified the intended support on 20/20 problems in each of the first four rows. All five arms kept zero active features on all 20 shuffled problems. The algorithmic adviser recovered three-way parity on 20/20. Native and helper recovered it on 0/20. On that task the algorithmic adviser reduced the large-error rate to 0.18% while retaining 90.4% interval coverage.

**Why the baseline matters.** The helper beat the silent adviser 60 times and tied it 60 times. On rare positives alone RMSE fell from 3.444 to 0.481. But adding even a silent adviser disables [the native automatic pair search on a stall](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/session/engine.py#L1893-L1900). The wide arm also recovers the effect. Crediting this comparison to better reasoning would misidentify a change in search breadth.

**Open issue [RH-01](../../BUGS.md).** In 565 consultations, 80 from 20 sessions met both R² ≥ 0.70 and large-error rate > 5%. F45 fired zero times. The [session](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/session/engine.py#L1353-L1405) passes `val_metrics.r2` and `val_metrics.cat_rate`. The [adviser](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/advisers/reasoning_helper.py#L381-L393) reads `val_r2` or `metrics.val_r2` and [checks](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/advisers/reasoning_helper.py#L418-L425) `catastrophic_rate`. F06, F34, F41 and F43 did fire. The observations within each session are dependent. No change was made to either component and the prediction effect of restoring these fields remains unknown. The outer H-ASA router supplies its own arguments.

**Design.** Seeds 712300–712319 crossed with six task indices. Each has 940 independent rows and eight permuted columns with correlated distractors, binary variables and a rare conjunction of expected frequency about 5.9%. Test rows were never passed to optimisation. Each session had 300 training, 240 validation (35% reserved for confirmation) and 400 test rows. Within-split label shuffling preserves the input correlations. Six rounds and 140 candidates were caps, so realised work varied. I reran the full comparison and repeated each task’s first seed in-process. Non-timing rows reproduced. [Code and sampling law](helper_trials.py) · [Per-seed results, predictions hashed, events and timings](helper_trials.json)

### 2. Does retaining and independently checking proposals help?

The [original peeler test](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/tests/test_astra_topological_peeler_audit.py#L70-L121) provides a way to test a design choice directly. Give the first stage 16 independent standard Gaussian variables. An input-only inspection cannot tell which affect the outcome. Set the response to **2 x₀ x₁ + 1.8 x₂ + Gaussian noise** of standard deviation 0.3. Each member of the pair alone has zero population correlation with the response. Their product is predictive.

Across 200 new seeds (912000–912199), all three relevant variables remained dormant after the initial Holm screen in 197 runs. The [recovery code](https://github.com/jutaipal/self-abstracting-networks/blob/4fee2568848df02bee7bc1da2f95af6230e2af75/san/hasa/topology.py#L1304-L1360) considers singletons and pairs, uses independent training and screening samples (240 and 160 rows) to nominate up to eight, then tests for consistent direction on 160 fresh rows with a nominal 0.05 divided by the retained count.

| Check | Observed result | Interpretation |
|---|---|---|
| Product recovered | 199/200 | A singleton-only search cannot propose it. That baseline scored 0/200 by construction. |
| Linear signal recovered | 198/200 | The singleton-only search also recovered it 198 times. |
| Both true terms | 197/200 | Matches the number of runs where all three inputs were dormant. |
| Absolute difference of the pair | 199/200 | A correlated alternative also passed. This test does not uniquely identify the generating equation. |
| Any other coordinate accepted | 6/200 | Extraneous selections remain possible. |
| Shuffled outcomes, independent confirmation | 7/200 (3.5%) | Exact 95% binomial interval 1.42–7.08%. |
| Shuffled outcomes, screening data deliberately reused | 26/200 (13.0%) | Invalid control measures the cost of selecting and confirming on the same rows. |

All three outcome arrays were independently permuted within their own splits. Only the verification data changed in the paired null comparison. There were 26 reuse-only errors and seven independent-only errors, giving **p = 0.00132** by a two-sided exact paired test. This is evidence that independent verification matters here. The nominal level is inside the interval. The experiment cannot certify general error control, unique recovery, or the historical necessity of the helper. [Code](helper_recovery.py) · [Nomination counts and accepted terms](helper_recovery.json)

### 3. Does the longer reasoning prompt help a language model?

I rescored existing runs, with no new model calls. The [protocol](https://github.com/jutaipal/reasoning_helper/blob/b484bb612fe3b50863ea4ac7e8c9423b905d68d9/fallacy_detector/hard_pairs/PROTOCOL.md#L1-L15) requires a flag at confidence ≥ 0.5 overlapping the target in the unsound example and no such flag on the sound twin. The [second protocol](https://github.com/jutaipal/reasoning_helper/blob/b484bb612fe3b50863ea4ac7e8c9423b905d68d9/fallacy_detector/wild/PROTOCOL.md#L1-L17) extends the comparison to a smaller model.

| Archived comparison | Full | Short or plain | Interpretation |
|---|---:|---:|---|
| Claude Opus 5.6, correct pairs | 38/39 | 38/39 | Same pairs, little room left. |
| Claude Haiku 5.5, correct pairs | 31/39 | 25/39 | Seven wins to one loss, exact two-sided p = 0.0703. |
| Haiku, flag anywhere in passage | 31/39 | 27/39 | Five wins to one loss, p = 0.2188. |
| MAFALDA development, AUC | 0.9344 | 0.9256 | [Archived interval](https://github.com/jutaipal/reasoning_helper/blob/b484bb612fe3b50863ea4ac7e8c9423b905d68d9/fallacy_detector/mafalda_test/RESULTS_DEV.md#L5-L15) for the difference spans −0.017 to 0.040. |
| MAFALDA labelled and unlabelled texts flagged | 27/30 and 3/30 | 25/30 and 2/30 | Additional detections came with an extra false alarm. |

The [Haiku result](https://github.com/jutaipal/reasoning_helper/blob/b484bb612fe3b50863ea4ac7e8c9423b905d68d9/fallacy_detector/wild/RESULTS.md#L18-L32) is suggestive. The same model family wrote the passages from the full prompt’s own categories. The trials had few repeats and potential awareness of the comparison. The [open reasoning tasks](https://github.com/jutaipal/reasoning_helper/blob/b484bb612fe3b50863ea4ac7e8c9423b905d68d9/fallacy_detector/open_tasks/RESULTS.md#L5-L21) showed little headroom. The [unexecuted B001 protocol](https://github.com/jutaipal/reasoning_helper/blob/35a00e59065eae4b5601b3940cf833f9b9d3b5e9/benchmarks/B001-purpose-first/README.md#L1-L3) supplies no model evidence. These exploratory comparisons cannot support a general accuracy gain. [Rescoring code](helper_prompts.py) · [Scores and discordant forms](helper_prompts.json)

## Remaining questions

| Status | Claim or goal | Next discriminating evidence |
|---|---|---|
| Disproven on this panel | Adding the current adviser always improves predictions. | All 120 native comparisons tied. A future adviser must beat automatic widening under matched resources, including on higher-order interactions. |
| Demonstrated in this model | Reusing screening evidence increased false confirmations. | Test dependence across batches and correlated rows before generalising to experimental data. |
| Deferred | Is the helper worth keeping as an agent prompt? | Randomise independent, context-reset research sessions to a short instruction, the layered rule alone and the full helper. Match token and time budgets. Blind reviewers to condition and score verified recoveries, unique errors and cost. |
| Deferred | Does the helper improve general scientific discovery? | Real independent projects and a second task family such as PWM500 remain untested here. The paired engine pilot showed no incremental prediction benefit. |
| Deferred | What is the historical contribution of distant predecessors? | Ask independent readers to code contemporaneous evidence without access to the ranks. Replace technical matches with dated direct links where possible. |

**Recommendation.** Keep the distinction between discovery and verification, an explicit path to recover discarded candidates and the multi-metric review. Treat the long checklist as targeted support. A default-on session adviser needs further evidence after RH-01 is resolved.

## Reproduction and scope

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, ReportLab 4.4.10. Run from this branch’s root with the SAN environment installed. All checks below read the committed data. New timing measurements are excluded from equality tests. The second test checks every stored recovery decision. There are no changes to SAN APIs or defaults.

```bash
export PYTHONPATH=.:benchmarks/attribution
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=benchmarks/attribution
nohup python3 "$d/helper_trials.py" > /tmp/san-helper-trials.log 2>&1
nohup python3 "$d/helper_recovery.py" > /tmp/san-helper-recovery.log 2>&1
nohup python3 "$d/influences.py" > /tmp/san-influences.log 2>&1
nohup python3 "$d/influence_brief.py" > /tmp/san-influence-brief.log 2>&1
```

For the optional archival check, materialise [the original sources](attribution.json) by source key in one directory and [the additional sources](influence_sources.json) in another. The following uses full local Git mirrors with the pinned commits. Each object is checked by its Git blob hash. Archive access is only needed to check primary sources and rescore the stored language model answers. All 174 locators were verified during the audit.

```bash
export RH_REPO=/path/to/reasoning_helper
export CHECK_ROOT="$(mktemp -d)"
nohup python3 - <<'PY' > "$CHECK_ROOT/export.log" 2>&1
from pathlib import Path
import os, subprocess, influences as i
root = Path(os.environ["CHECK_ROOT"])
for group, entries in [("base", i.sources), ("extra", i.extra)]:
    (root/group).mkdir()
    for k, row in entries.items():
        repo = os.environ["RH_REPO"] if row.get("repo", "").endswith("/reasoning_helper") else "."
        ref = row.get("ref", row.get("commit"))
        data = subprocess.check_output(["git", "-C", repo, "show", ref + ":" + row["path"]])
        (root/group/k).write_bytes(data)
PY
nohup python3 "$d/helper_prompts.py" "$CHECK_ROOT/extra" > "$CHECK_ROOT/prompts.log" 2>&1
nohup python3 "$d/influences.py" --cache "$CHECK_ROOT/base" --extra "$CHECK_ROOT/extra" > "$CHECK_ROOT/check.log" 2>&1
```

[Reference scores](reference_catalogue.tsv) · [Source assignments](influence_links.tsv) · [Weighting and source checks](influences.py) · [Raw summary with input hashes](influences.json) · [Brief renderer](influence_brief.py)

SHA-256 of `influences.json` · `2cdf7fe0a71adacf7786c1c94f45b5c731beffa6a333c2350ad285fee477af48`
