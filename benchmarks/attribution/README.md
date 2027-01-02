# Where did SAN's ideas and results come from?

**Composition (SC) was the original objective. Adversarial self-abstraction (ASA) was the means. The mathematical understanding came later.**

The preamble sets out the problem and leaves many decisions open. Jussi Taipale's early prompts already ask for internal rewiring, competition between alternative circuits, description length and memory. Later prompts introduce the adversarial comparison, the external hierarchy and translation between languages. The agents supplied concrete algorithms, proofs, controls and sometimes evidence against the motivating conjecture.

[Reasoning helper repair and independent checks](RH_REPAIR.md) · [Three-page brief](RH_repair.pdf) · [Verified results](helper_repair.json)

[RH-01 repair and fixed-compute tests](RH_COMPUTE.md) · [Recovery and catastrophic error brief](RH_compute.pdf) · [Trial results](helper_results.json)

[Did the reasoning helper help?](INFLUENCES.md) · [Weighted references and intellectual origins](REFERENCE_MAP.md) · [Three-page brief](SAN_influences.pdf)

[Minimum idea basis and MDL estimates](IDEA_BASIS.md) · [Contributor map](IDEA_MAP.md) · [Three-page brief](SAN_idea_basis.pdf)

[How much follows from the preamble?](PREAMBLE.md) · [Three-page research brief](SAN_preamble.pdf) · [Dated comparisons and controls](preamble_results.json)

[Read the 142 records with their sources](INDEX.md) · [Attribution set](attribution.json) · [Replay results](results.json) · [Code](attribution.py)

This is a selected audit of 19 overlapping outputs as of 1 January 2027. The reference preamble is [main at 8e5597e2, lines 1–5](https://github.com/jutaipal/self-abstracting-networks/blob/8e5597e285354b650dc65cc89f862e914744dbbc/README.md#L1-L5). It is important to separate what those lines say, what was already present before them, and what choices a successful implementation still has to make.

## Research history

**The problem.** Jussi Taipale dates his group’s work on the gene regulatory code to 2003. His group saw a mismatch between biophysical measurements and features learned by end-to-end CNNs. Combining them was a familiar difficulty in the field. The date refers to the group’s research. [Taipale’s account](https://github.com/jutaipal/self-abstracting-networks/blob/5422146a6c2cc5e8b8093b2a660762b1e1a5e470/prompts/2027-01-01-san-objective-and-method.md#L5-L25) uses SC and ASA retrospectively.

**The objective.** The group wanted one predictive model that could use measured biophysical features together with what the network learned from data. A [20 December 2026 prompt](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-20-matrix-feature-revision/README.md#L7) describes this goal in the language of sequence-to-expression modelling. The [music discussion](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L2228-L2246) later gave the idea a general interface for composing features across domains. Taipale specified the interface and adopted the name SemanticComposer. Gemini implemented it.

**The means.** In the [first six ASA prompts](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/priority_1_adversarial_self_abstractor.md#L683-L724), Taipale specified how a learned critic could expose omissions in an interpretable model, guide revision and suggest experiments that might improve both models. He asked for the build in prompt 5. Gemini implemented it in Antigravity.

**The mathematics.** [Prompt 20](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/priority_1_adversarial_self_abstractor.md#L791-L794) asks for a mathematical analysis of ASA and Lean proofs. That order independently documents a build request followed by a theory request. On 1 January, Taipale asked [when composition and decomposition are dual](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2027-01-01-sc-hasa-duality.md#L7-L15) and [how to translate between representations](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2027-01-01-urhasa.md#L9-L13). The broader account of when the ideas became clear comes from Taipale. It neither dates all mathematical work in SAN to this period nor establishes a general orthogonality claim about graphs and mathematics.

The `programme` group joins these five records of motivation, objective, early documentation, method and later interpretation. The `adversary`, `composition`, `duality` and `translation` groups preserve separate credits for subsequent work.

## Who built the first ASA?

[Antigravity session 52369521](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/priority_1_adversarial_self_abstractor.md#L683) identifies Gemini `gemini-4-neon-high` and [commit 7fdb581b](https://github.com/jutaipal/self-abstracting-networks/commit/7fdb581b224987765bfa9db109ca3d4eada1715b). The [second archive](https://github.com/jutaipal/self-abstracting-networks/blob/d5a46c86b5b3bda3e9a015f4900e351f72fc6ac5/signed_recursive_autoseed/prompt_archives/priority_1_adversarial_self_abstractor.md#L683) is byte-identical. The two copies count as one source of testimony. The initial commit and its two successors contain progressively longer copies of the same opening exchange.

| Commit on 28 December 2026 | User prompts matching the 85-prompt session | Last recorded request |
|---|---|---|
| [7fdb581b](https://github.com/jutaipal/self-abstracting-networks/blob/7fdb581b224987765bfa9db109ca3d4eada1715b/adversarial_self_abstractor/PROMPTS.md#L5-L26) | 1–6 | Consider the name self-abstractor |
| [9776ac37](https://github.com/jutaipal/self-abstracting-networks/blob/9776ac37ec357836fd7604d7eae1e457abb62a06/adversarial_self_abstractor/PROMPTS.md#L28) | 1–7 | Commit and continue |
| [40c6272b](https://github.com/jutaipal/self-abstracting-networks/blob/40c6272ba842c5e4ac6bb088709a02d6ed7b02b7/adversarial_self_abstractor/PROMPTS.md#L30-L32) | 1–9 | Run one iteration and preserve previous versions |

[Antigravity’s report relayed by Taipale](https://github.com/jutaipal/self-abstracting-networks/blob/5422146a6c2cc5e8b8093b2a660762b1e1a5e470/prompts/2027-01-01-san-objective-and-method.md#L39-L43) describes direct file writes from 00:26:11 to 01:02:38 UTC and a direct Git commit at step 223 at 01:03:20 UTC. It rules out a ZIP import. The Git timestamp agrees. The local tool log was unavailable for independent review.

The [Git comparison](commit_evidence.tsv) covers all 62 commits listed for the ASA directory at `71a89115`. The author labels are Antigravity Agent on 50 and jutaipal on 12, including the first. Four Claude comparison commits identify Claude and have valid signatures. Four documented Antigravity GenInt commits also use the unsigned jutaipal account. Neither the account nor a workspace path determines which model ran. The archived session identifies the model.

**Claude’s contribution.** The [27 December review](https://github.com/jutaipal/self-abstracting-networks/blob/b8612bba21132d14eef5a120c79bc5de65c79244/prompts/2026-12-27-claude-critical-review/README.md#L8-L38) covered prior work, numerical checks, statistical power and missing controls. Its [11 supplementary records](https://github.com/jutaipal/self-abstracting-networks/blob/57ff6685a704ad8407ad9e36f5ade20f59245434/benchmarks/attribution_supplement_20270101_claude_review/supplement.json) add ten acts in the ledger. The eleventh corroborates the existing `asa_request` record. The numerical checks are credited as reported by Claude. Adoption of its suggested framing and model combinations remains open. No evidence links that review to implementation of the first ASA.

## What the early records establish

[Earlier recovery snapshot](RECOVERY.md) · [Remaining attribution gaps](GAPS.md) · [Gemini archives](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/INDEX.md)

| Question | Attribution | Check |
|---|---|---|
| Who made the first rewiring experiments? | Taipale proposed local replacement and MDL selection. ChatGPT supplied the frozen-circuit pilot, Boolean rewrites, continuous gates and discrete edits. It later delivered Hasse, wake–sleep and bilinear experiments. | Eleven original deliveries and all 166 files in the 12 December snapshot match Git. The original README was already in the generated package before upload. |
| Who made the reachability proof? | Taipale posed the optimisation question. ChatGPT constructed the local sign trap and expanded path on 17 December. A later ChatGPT exchange supplied an exact global certificate on 18 December. Claude's staircase tested a different mechanism. | The two saved benchmark programs match Git. The proof attribution rests on the exchanges and mathematical details. The first steps have Lean sources. The global gap of 61/80 follows by completing squares. |
| What did the controlled comparison show? | A paired sign edit preserves strong predictions. From near the trap, 4,000 local steps reached the optimum in 0/100 cases versus 100/100 with the edit between two blocks of 2,000 steps. | The initial random-start control reached the optimum 81/100 times. This limits the conclusion to a particular local obstruction. |
| Who specified Layer Cake? | In the [music compression conversation](https://github.com/jutaipal/self-abstracting-networks/blob/33b7adc0d275ccbe1d16a2f2c9494f26e6cbdcad/docs/prompt_archives/priority_4_visionary_creativity_primitives.md#L461-L478) Taipale asked to subtract features in layers, reconstruct jointly and stop at the sampling limit of mutual information. | The implementing Git identity is Antigravity Agent. The first exact test and one-bit switch proposals remain open. |
| Who designed the H-ASA comparison? | Taipale requested hierarchical control. The ChatGPT review, attributed to Astra in SAN, specified a critic, an ideal decision value, matched decoys and a controlled comparison crossing hierarchy with human hints. Gemini formalised and implemented the director and ran the study. | The [mission](https://github.com/jutaipal/self-abstracting-networks/blob/33b7adc0d275ccbe1d16a2f2c9494f26e6cbdcad/docs/prompt_archives/priority_2_autoseed_graph_layer_cake.md#L338-L436) also refers to an earlier proposal. Its full contents are missing. |

The four additional archives now contain 612 entries across 18 threads and 564 distinct prompt texts. The new origin thread adds 85 entries to the earlier snapshot. Three marked omissions remain in older threads. Repeated instructions and quoted drafts count as messages, with no implication of independent authorship.

## What the music archive changes

**Taipale specified the general interface. Gemini implemented it. A separate API review shaped the boundary between semantic and numerical operations.** The previous audit left the proposer unresolved because it had the code and a later comparison request. [Music prompts 377–380](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L2228-L2246) explicitly request a general injector, cross-domain composition, nesting and a numerical path that reports its guarantees. The user accepts the name in prompt 379. The original suggestion of the name remains unattributed. [Prompt 384](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L2263-L2301) relays the API review, and [the archive header](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1-L7) links the implementation to Gemini and Antigravity.

[Which evidence to recover next](GAPS.md) · [Earlier audit](https://github.com/jutaipal/self-abstracting-networks/tree/4567ddcf74bef9da7829f3bff0227e18b5086be3/benchmarks/attribution)

| Music-thread input | Transfer into the research programme |
|---|---|
| [Whole-piece and short-window classifiers, superficial mixtures](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L980-L1030) | The [residual proposer](https://github.com/jutaipal/self-abstracting-networks/blob/0d91585365b0196f247ecb78026a8da0d43dd094/san/asa/deeplift_proposer.py#L1-L15) and [confounder audit](https://github.com/jutaipal/self-abstracting-networks/blob/0d91585365b0196f247ecb78026a8da0d43dd094/san/guards/confounder.py#L1-L12) explicitly cite the mixer theory. |
| [Preserve a base while nesting new detail, then reverse the process](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1040-L1070) | The [few-shot planning module](https://github.com/jutaipal/self-abstracting-networks/blob/0cbf7a3e6277f99fd472a856f327bfa8f75e7b4f/san/hasa/red_plenty.py#L1-L14) carries over the idea of keeping large-scale structure fixed during augmentation. |
| [Topology and sequential Holm screening](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1541-L1591) | A subsequent [Astra review](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1795-L1809) separates early exploration from verification and requests reversible peeling. |
| [Ordinary, associative and visionary directions](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1596-L1605) | A [separate Codex audit](https://github.com/jutaipal/self-abstracting-networks/blob/4c62868c8fa16ed28697143236be1cbb8004934d/benchmarks/creativity_vector_null/README.md#L7-L21) challenged the interpretation. We recounted the archived Gaussian controls. At 64 × 5 and 220 × 40 the visionary rank was positive in 100/100 runs with arbitrary labels at each size, versus 1/100 and 0/100 without labels. A positive rank by itself is insufficient evidence of creativity. |
| [Formula for two frames relayed from Astra](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L1874-L1906) | The [frame consolidator](https://github.com/jutaipal/self-abstracting-networks/blob/baa6f3645a9d037d0cd337d9ae2cf0538cae27d7/san/hasa/frame_consolidator.py#L1-L17) names the same three Codex commits. This is one formal contribution and a later implementation. |
| [Voice model comparison and onset control](https://github.com/jutaipal/self-abstracting-networks/blob/d4e10a5fe706a0caadb663b5e7f038d8bcd168db/docs/PROMPTS_ARCHIVE_2027_01_01.md#L2415-L2427) | The original singer and the later Vela changes have distinct records. The handoff cites the same commits as the Codex archive. |

The archive has 408 consecutively numbered prompts and 407 distinct text strings. The two repository copies have identical Git blobs. We count them once. A user message can contain an earlier assistant answer, an adopted suggestion or another person's feedback. The archive is insufficient for attributing every turn to its first author. A technical transfer does not by itself establish an improvement in prediction.

## The preamble itself has a history

- The [2 December conversation](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-02-neural-network-rewiring/README.md#L5-L41) already describes rewiring and local replacement. The public archive leaves the MDL time blank. The retrieved exchange places it around 08:25 UTC.
- The [12 December snapshot](https://github.com/jutaipal/self-abstracting-networks/blob/ddc98fdc733790b8588b02cfaee637d822666ad8/README.md#L1-L6) opens with simpler reusable representations and retention of supported particulars. The [archived prototype](https://github.com/jutaipal/self-abstracting-networks/blob/95b78376d1a593f21bc21996bef713ddce038325/archive/dream_rewire.py#L1-L17) already implements local distillation and MDL. The individually saved ChatGPT file dates this implementation to 2 December.
- In [the 18 December drafts](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-17-cnn-scaling-trap-leakage/README.md#L101-L193), Taipale distinguishes algorithm from parameters and develops the metaprogram formulation. [Reversible edits](https://github.com/jutaipal/self-abstracting-networks/blob/b7fe99951cd1f489afa24752268eb855f7bf2095/README.md#L1-L3) and [the prior-integration paragraph](https://github.com/jutaipal/self-abstracting-networks/blob/b44fb82db78fc4a40e8ae3698cc7c088707bf070/README.md#L1-L5) are visible on 18 and 20 December respectively.
- The [29 December diff](https://github.com/jutaipal/self-abstracting-networks/commit/697006625ca722e1465a89085ce8312a17ce11bb) replaces the opening claim with today's sentence about data, capacity and search. [The prompt log](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/2026-12-29-adversary-capacity.md#L3-L17) links this edit to a Codex session and a human request to update main. The README's human authorship statement is strong evidence of conceptual and drafting credit. A literal claim about every word of the current version would require more evidence.

## Who contributed what?

| Contributor | Documented contribution | Evidential limit |
|---|---|---|
| Jussi Taipale | Original composition objective, prior integration, long-tail comparison, ASA strategy, adversarial generator and critic, hierarchy outside ASA, self-revising translator, tests of duality and grounding | A request establishes direction. A user may adopt suggestions or relay a drafted mission. |
| ChatGPT | Rewiring pilots, first README package, discrete proxy example, sign trap and expanded paths, drafting and design reviews | File matches establish delivery. The proofs are linked by timing and content. Exact historical model variants are unknown. |
| Claude | Challenged the inference from human learning to fixed-data accuracy, suggested separate tests and ablation, designed and ran the staircase benchmark, reviewed prior work and checked statistics | The earlier critique is quoted inside a user message. The staircase benchmark has a Claude commit. The 27 December review is a separate session. |
| Gemini | First ASA implementation in Antigravity, inference-time revisions, persistent SAN sessions, external H-ASA orchestration, director and critic, finite decision theorem, SC and the original singer | Session evidence varies by record. The Git author often reads Antigravity Agent. |
| OpenAI Codex | Critic visibility test, graph extraction, SC and H-ASA duality work, polynomial comparison, urHASA writers, common-language and intervention studies | Session records tie these artifacts to commits made through the project account. |
| Antigravity Agent | Mixer transfer, planning, graph work and peeler redesign | Git identity for these changes. Individual entries lack an explicit implementation-to-model mapping. |
| Astra | Relayed review of discovery and verification, bounded graphs and design direction | The independent H-ASA review is counted once under ChatGPT with its Astra attribution preserved. Other references retain the label in the source. |

The unit is a **documented act**. The same idea can have a proposer, a critic, a person who commissioned a test, a programmer and a later evaluator. For example, [a user prompt quotes Claude's criticism and then asks to formalise it](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-17-reachability-transfer-homology/README.md#L37-L52). The ledger separates the criticism from its adoption. Counting commits, lines or records as shares of intellectual credit would misclassify this exchange.

## Two ways to see the additional contributions

**A choice with the same predictive output.** Two exact encodings of the same 3,072 cross-source polynomials cost 44.0625 bits per expression with mixed storage and 47.8685 after translating the jointly learned library and data to powers. These means were recomputed from the six [raw banks](https://github.com/jutaipal/self-abstracting-networks/blob/4429b8724f689154978db58dd0d2785d82a85412/benchmarks/math_self_abstraction/results/compositions.json). The [study](https://github.com/jutaipal/self-abstracting-networks/blob/4429b8724f689154978db58dd0d2785d82a85412/benchmarks/math_self_abstraction/README.md#L11-L30) reports exact reconstruction. Charge the mixed decoder an extra $c$ bits per 512-item bank. In this pairwise comparison the mean preference switches at $c=512(47.86848958-44.0625)$, approximately 1,948.67 bits. Both choices implement pooling and reversible expansion. The preamble leaves the price and the available representations open, so it cannot determine even this binary decision.

**An outcome capable of contradicting the request.** Taipale asked for a trap for holistic learning. Claude's [staircase test](https://github.com/jutaipal/self-abstracting-networks/blob/5a2f4674a207574a64667d1e18fc8260f6f92c29/benchmarks/mechanism_resolved/trap/README.md#L31-L47) instead exposed residual screening. At 48,000 training cases, [raw excess MSE](https://github.com/jutaipal/self-abstracting-networks/blob/5a2f4674a207574a64667d1e18fc8260f6f92c29/benchmarks/mechanism_resolved/trap/models_71001_48000.tsv) was 0.908 for the network, 1.197 for the conditional method and 36.718 for recursive screening. This single synthetic seed establishes a counterexample to the expectation for that test. It cannot rank these methods generally.

A third distinction is between asking for a hierarchy and specifying when it pays. Gemini's [finite decision theorem](https://github.com/jutaipal/self-abstracting-networks/blob/2b2a960772212b3fcf47c0d316778b039e432c31/adversarial_self_abstractor/proofs/HASADirectingTheory.lean#L217-L227) expresses the gain over a fixed action as the ideal value of directing minus policy regret and cost. That statement needs a task distribution, actions, gains and a cost model. The preamble supplies none of their values.

## How the attribution set works

Each record has a stable ID, actor, role, claim, evidence basis, relation to the preamble, directed links and line-level references with SHA-256 digests. The links are curated relationships such as responds, measures, uses and parallels. They give readers context. A link alone establishes neither strict temporal priority nor a causal dependency. All 142 records have actor labels. Some identify a review, a Git account or a reported contribution. The [remaining gaps](GAPS.md) distinguish these from a known model or a documented first proposal.

The preamble tags distinguish an express idea (`stated`), another premise, test or design (`additional`), an observed outcome (`result`) and a documentary event (`record`). These are interpretive tags. An additional idea can predate the prose. The group named `preamble` includes the surrounding discussion. To select only express claims, filter all records on `preamble="stated"`.

- **SC** receives each selected ID as a structural concept. Its explicit credits carry role, actor, evidence basis and a digest of the record and source pointers. Neutral style settings keep unsupported aesthetic judgments out of credit. The plan references the registry. A free-text rendering or a style vector alone cannot recover the records.
- **H-ASA** uses the existing finite graph and polynomial subgraph extractor. Each record gets an input marker. Each node adds its marker and the expressions of its listed predecessors. With nonnegative coefficients, the support is exactly the documentary closure by induction. Each subgraph is encoded, decoded and evaluated on unit markers. Support counts a shared ancestor once. Path multiplicity has no interpretation as credit. The registry retains typed edges and provides the chosen roots.
- **urHASA** learns both directions between set union, intersection and difference, and a Boolean ring with XOR and multiplication. The input is a pair of complete, aligned membership tables. Pointwise equality of the primitive rewrites extends to nested terms by structural induction. The translator acts on record membership. It receives no evidence from which to discover a person's identity.

For two overlapping outputs A and B, retracting B from their union must preserve shared contributions. The retained set is `(A ∪ B) ∖ (B ∖ A) = A`. In the translation and composition example the common SC implementation and its documented proposal survive. Simply deleting all of B would lose both. Without the named roots or another trace, union cannot be inverted uniquely.

## Verification

| Check | Observed |
|---|---|
| Source audit | 127 pinned SAN file references, 336 distinct line ranges. Every downloaded file matched its Git blob and every recorded range matched its digest. |
| SC → H-ASA → SC | All 171 unordered pairs of 19 groups matched exactly, including 101 with overlap. The 291 group memberships reduce to 142 records. |
| urHASA | For each direction, all eight Boolean inputs and all 6,859 ordered triples of groups agreed with independent set arithmetic for the tested nested query. Union alone could express neither intersection nor removal. |
| Damaged data | Rejected 57 altered plans and four malformed ledgers. |
| Swapped actors | All eleven swapped histories round-tripped against themselves and preserved the chosen SC style vector. All eleven failed against the independently fixed ledger. |

**Reversibility preserves a supplied history. It cannot establish authorship.** The controls test a deterministic adapter. They do not estimate a false-attribution rate or validate the human reading of each passage. Evidence remains partial, and the user archive omits many assistant responses. The archive for H-ASA places one instruction at 13:29 UTC while its associated outer-loop commit carries 13:27 UTC. The corresponding content agrees, but that clock ordering is unsuitable for a priority claim. I replayed the Boolean circuit twice and checked the sign-trap algebra independently. No model retraining or Lean build was repeated.

## Reproduce and extend

The source check verifies the public blob and line digests, 13 early files against the original SHA-256 manifest, the prompt counts, the two origin archives, the three Git prompt logs, the Claude supplement and the archived numerical controls. It cannot re-query conversations or private attachments. The upstream Autoseed Graph file is linked separately in `layer_code.external_source` and was checked at recovery time. The [evidence notes](RECOVERY.md) distinguish file matches, document matches and conversation matches.

Use a checkout of `san-attribution-audit` with NumPy. Commands run from the repository root. The local replay needs only this branch. The optional source check also needs the cited Git objects from the research and prompts branches.

```bash
export PYTHONPATH=.
nohup python3 benchmarks/attribution/audit.py > attribution-replay.log 2>&1
nohup python3 benchmarks/attribution/audit.py --git > attribution-evidence.log 2>&1
nohup python3 benchmarks/attribution/attribution.py programme > programme.json
nohup python3 benchmarks/attribution/attribution.py adversary claude_review > asa-review.json
nohup python3 benchmarks/attribution/attribution.py origins testing --actor ChatGPT > early.json
nohup python3 benchmarks/attribution/attribution.py direction --actor Gemini > director.json
nohup python3 benchmarks/attribution/attribution.py translation composition --plan > plan.json
```

```python
from benchmarks.attribution.attribution import Ledger

book = Ledger()
names = ("translation", "composition")
ids = book.compose(*names)
plan = book.sc(ids).to_dict()
local = book.from_plan(plan, *names)
graph, roots = local.hasa()
part, code, paths = local.decompose(graph, roots["translation"])
assert part == book.compose("translation")
assert "sc_origin" in book.restrict(part, actor="JT")
assert "sc" in book.restrict(part, actor="Gemini")
```

To extend the history, add a new ID for each proposal, investigation, correction or measurement. Link the exact prompt and artifact revisions separately. Record quotations and adopted advice under distinct roles. For missing evidence retain the unknown label until an independent source resolves it. A stronger future audit would have a second reader code a blinded sample of prompt–artifact pairs and report disagreements. The counterfactual value of a hint would require paired, independently reset research runs with the same prior information and budget, with and without that hint.

OpenAI Codex (GPT-6), 1 January 2027. Python 3.12.16, NumPy 2.3.5. The ledger audit is deterministic. The separate Boolean circuit replay used seed 0. Historical seeds and original per-bank costs are in [results.json](results.json). Native code pinned at [932ca5c9](https://github.com/jutaipal/self-abstracting-networks/tree/932ca5c9dcc56ac11576d7d3baed3f0a4a765658). The SAN implementations are unchanged.
