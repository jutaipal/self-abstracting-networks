# What follows from the SAN preamble?

**The preamble specifies a direction. Each of the 15 research groups still requires at least one further decision.** A programmer could build a system with reversible feature editing and measured priors while omitting the learned adversary, the hierarchical director and the language translator. A small exact example below shows why.

[Human brief](SAN_preamble.pdf) · [Prior attribution set](https://github.com/jutaipal/self-abstracting-networks/tree/2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f/benchmarks/attribution) · [All contributions and source passages](INDEX.md) · [Results](preamble_results.json) · [Reproduction](#reproduction)

## Which opening text?

Several dated statements answer different questions. The original *scientific objective* was to compose measured biophysical knowledge with what a model learns from data. Taipale described ASA as the means and the mathematical understanding as later. This is a retrospective account. The [20 December request](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-20-matrix-feature-revision/README.md#L7) independently records the practical objective. The later music-inspired SemanticComposer software generalised it.

| Opening text in December 2026 | What the text specifies | Whole records covered out of 109 | Research groups with an explicit link out of 15 |
|---|---|---:|---:|
| [12 December snapshot](https://github.com/jutaipal/self-abstracting-networks/blob/ddc98fdc733790b8588b02cfaee637d822666ad8/README.md#L1-L3) | Simpler, reusable representations, supported particulars, less noise and better prediction | Partial goals only | No whole-record link |
| [18 December, first personal paragraph](https://github.com/jutaipal/self-abstracting-networks/blob/b358e56da08e01adafea6d2d6c19819e34b8096a/README.md#L1-L2) | Learn features during training or later, with attention to rare features | Partial goals only | No whole-record link |
| [18 December, revised paragraph](https://github.com/jutaipal/self-abstracting-networks/blob/b7fe99951cd1f489afa24752268eb855f7bf2095/README.md#L1-L3) | Rewiring, the algorithm–parameter distinction and reversible pooling, splitting or extension | 3 (2.8%) | 4 |
| [20 December, two paragraphs](https://github.com/jutaipal/self-abstracting-networks/blob/b44fb82db78fc4a40e8ae3698cc7c088707bf070/README.md#L1-L5) | Adds the practical composition objective, recorded twice | 5 (4.6%) | 12 |
| [29 December wording retained on main](https://github.com/jutaipal/self-abstracting-networks/blob/8e5597e285354b650dc65cc89f862e914744dbbc/README.md#L1-L5) | Adds the Codex-linked editorial change on data, capacity and search | 6 (5.5%) | 12 |

I use the first complete two-paragraph version for the detailed comparison. The first two rows have important content that falls below this audit’s whole-record threshold. For example, a goal of generalising from particulars leaves open whether to rewire a network. The [rest of the 12 December snapshot](https://github.com/jutaipal/self-abstracting-networks/blob/ddc98fdc733790b8588b02cfaee637d822666ad8/README.md#L20-L21) describes work including wake–sleep, algebraic rewrites and a description-length penalty. Treating that whole file as a preamble would leak the experiment designs into the question.

### The denominator matters

The frozen ledger contains 142 documented acts. The main comparison uses its 6 entries marked `stated` and 103 marked `additional`. The other 17 documentary entries and 16 result entries are preserved, with their credits. These categories are imperfect. For example, the H-ASA design review is documentary yet contains important independent choices. It appears below.

- Against 20 December, five acts map to the text. Three concern rewiring, the metaprogram and edits. The practical objective appears twice as `sc_objective` and `prior`. Collapsing this pair gives **4/108 (3.7%)**. The original five entries are retained in the source.
- Including the two design reviews and Claude’s missing-control criticism gives 5/112. Excluding commissions and handoffs gives 5/97. Using only the 15 research groups gives 5/108. Counting every act including results and archives gives 5/142. These choices measure sensitivity to bookkeeping. None is a measure of intellectual value.
- Of the 104 other acts relative to 20 December, 50 carry Taipale’s label. These comprise 16 proposals, 12 experiment requests, 8 commissions, 7 questions, 4 handoffs, 2 criteria and 1 constraint. The remaining 54 labels include ChatGPT (11), Gemini (13), Antigravity Agent (15), Codex (9), Claude (2), Astra (2), an API review (1) and family feedback (1). Codex’s later wording change accounts for the difference between 104 and 103. These figures exclude the separate documentation and result categories, including most of Claude’s review.
- Antigravity Agent can be just a Git identity. Astra can be a relayed designation for a ChatGPT review. Keep labels at the resolution supported by each record. In particular, the H-ASA design review counts once. [What remains unresolved](GAPS.md).

### Extra information can precede the prose

A conservative set of **18 additional acts** was already documented by the time of the revised 18 December paragraph, including eight by Taipale, eight by ChatGPT and two by Claude. The list uses dated exchanges, bounds from adjacent turns and matching artifacts. It is a lower bound based on the recovered chronology, not a census of first inventions. [Early exchanges and artifacts](RECOVERY.md) · [17 December comparison request](https://github.com/jutaipal/self-abstracting-networks/blob/eb683acf638c975c136c36105f9e0737344442f6/prompts/2026-12-17-reachability-transfer-homology/README.md#L37-L52).

The local sign trap is particularly informative. Taipale asked about a learning path that misses an available solution. ChatGPT supplied a concrete example and later the global gap of 61/80. Claude’s separate experiment found that an end-to-end network beat the conditional prototype in its staircase setting. A general principle about search permits both outcomes. It does not determine either one.

## Decisions the text leaves open

For each of the 15 groups, the table names an observed additional decision and a compatible alternative. The alternatives are analytical counterexamples to uniqueness. They are neither reports of alternatives actually tried nor assertions of equal performance. The linked records in [the index](INDEX.md) trace the individual roles. The table condenses related acts rather than treating every handoff as a distinct idea.

| Research group | Addition and credit | A choice the same preamble allows |
|---|---|---|
| origins | **Compete local circuits on shared boundaries and score their description length.** Taipale proposed dream replacement and MDL. ChatGPT built the frozen probes, rank candidates and Hasse and wake–sleep pilots. | Select reversible edits by held-out error under a fixed parameter cap. |
| testing | **Separate an optimisation trap from missing evidence, and test it at equal cost.** Taipale posed the reachability question. ChatGPT supplied the sign trap, path expansion and global certificate. Claude proposed matched ablations and built a distinct staircase test. | Study rare-feature recovery with random restarts and omit the signed construction. |
| adversary | **Train a critic to find missing mechanisms, revise the generator and replace a failing critic.** Taipale specified the loop and critic renewal. Gemini built ASA. ChatGPT drafted the recursive brief. Antigravity implemented that extension. | Fit the same prior-informed predictor by supervised error and compare validation residuals directly. |
| inference | **Revise abstractions on counterexamples during inference.** Taipale proposed the timing. Gemini implemented collision handling and consolidation. | Freeze the edited graph before deployment. |
| direction | **Put a controller outside the loop and learn which specialist is worth its cost.** Taipale requested the hierarchy and advisers. ChatGPT, credited as Astra for this review, specified the director, critic, matched decoys and factorial test. Gemini formalised the value condition and ran the comparison. | Use one fixed sequence of edits with a uniform budget. |
| decomposition | **Screen and peel manifolds sequentially, with a route back for rejected features.** Taipale proposed sequential Holm tests. Antigravity built the peeler. A review relayed as Astra requested separate verification and dormant recovery. Codex added subgraph extraction. | Refit all candidate groups jointly with a fixed sparsity penalty. |
| composition | **Generalise nesting to a cross-domain SemanticComposer with a separate numerical injector.** Taipale specified the interface in the music thread. Gemini built it. The relayed API review recommended separating the numerical path. | Combine measured and learned features in one domain by concatenation and a shared readout. |
| duality | **Test when composition and decomposition preserve observable distinctions.** Taipale asked for duality and round trips. Codex analysed conflicting equations and the extra trace needed to preserve distinctions. | Keep an edit history and restore the old graph without translating between two languages. |
| translation | **Learn both conversion directions and design an intervention to distinguish anonymous actions.** Taipale requested self-revising translation, common-language discovery and grounding. Codex built the writers and tested identification. | Use a fixed representation or a hand-written one-way conversion table. |
| compression | **Charge reusable definitions and test whether different bases change the price of exactly the same computation.** Taipale asked for reciprocal compression. Codex built the polynomial comparison and measured costs. | Charge only a fixed dictionary and never translate between bases. |
| mixer | **Use music to test local versus global shortcuts, then transfer residual checks and layer removal.** Taipale requested local and global tests, subtraction and joint recovery. Antigravity linked mixer diagnostics to residual proposals and implemented Layer Cake. Codex designed phrase controls. | Check shortcut dependence with held-out tabular subgroups alone. |
| planning | **Reverse nested synthesis for few-shot planning and separate proposal from frontier auditing.** Taipale proposed the inversion and asked who explores. Antigravity implemented prior mixing and split the roles. | Fit a single regularised model on the sparse examples. |
| creativity | **Separate ordinary, associative and visionary variation and challenge the labels with noise.** Taipale set the question and labels. He credited Gemini for the three-way split. Gemini implemented it. Codex found a supplied-label artifact on noise. | Use a continuous score without labelled creativity classes. |
| frames | **Ask when incompatible descriptions need separate axiom sets and how to count them.** Taipale posed the count. Codex reduced a restricted case to conflict colouring. Antigravity integrated it. Family feedback separately prompted iterative deepening. | Use one unexamined axiom set and limit the research to statistical learning. |
| voice | **Test reversibility by editing voice onsets and rolling back harmful changes.** Taipale requested singer tests. Gemini built the original engine. Codex implemented selective edits and rollback. | Study reversibility solely on synthetic regression tasks. |

### The most consequential distinction

A practical composition objective need not imply adversarial training. Consider three binary features, two learned inputs u and v and one measured feature r. Use the predictor

`f(u,v,r) = k(u+v) + d(u−v) + hr`.

Two observations, (1,1,0) → 4 and (0,0,1) → 3, fix k = 2 and h = 3. They leave d free. A learner can begin with a pooled feature and record an undoable split into weights k+d and k−d. A prechosen third observation at (1,0,0) identifies d by subtraction. An adversary is optional.

For each of d = −1, 0 and 1, the program checks all eight binary inputs exactly. Before the third observation the pooled predictor misses 4, 0 and 4 of the six remaining inputs, respectively. After it, the split rule matches all five still-unobserved inputs in each case. The representation family is supplied. This tiny construction illustrates an alternative to the critic without claiming a general sample-efficiency advantage. It also explains why the decision to split requires information beyond the objective.

## What the graph adds

Two records, Taipale’s early rewiring proposal and the retrospective composition objective, already touch the same 12 research groups as all five 20 December records. Four pairs achieve that coverage. No individual record does. The most connected extra proposal is Taipale’s ASA request, present in nine groups on the full graph. The music mission, local and global classifier experiment, and nesting request each appear in six.

This broad connectivity is sensitive to link semantics. Removing weak contextual and comparison links leaves eight groups in contact with the two-paragraph text. Removing retrospective links alone leaves eleven. Removing both leaves three. Removing the ASA request alone leaves nine. Under the weak-link exclusion the music classifier comparison still appears in five groups while the ASA request appears in two. The three groups with no full-graph match are testing, frames and voice. Testing is clearly relevant to reachability even though its branch lacks an explicit link. Missing links do not establish historical independence.

In a control that preserves the number of records in each actor and role stratum, **all 17 possible assignments** touch exactly 12 groups. The two objectives and two formulations stay fixed, leaving only a choice among Taipale’s proposals. Their four fixed records already account for all 12 groups. Consequently the overlap count has no discriminating power for the fifth contribution in this control. It supplies no estimate of how likely these ideas were to emerge.

## What SC and urH-ASA actually did

This analysis uses the [frozen 142-record ledger](https://github.com/jutaipal/self-abstracting-networks/blob/2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f/benchmarks/attribution/attribution.json) and the 19 memberships previously recovered by the H-ASA subgraph extractor. The script checks them against fresh graph traversals. The 15 research groups exclude the programme history, preamble, user guide and Claude review groups. These exclusions apply only to the research-group count. They do not remove contributions from the ledger.

1. Native SemanticComposer (SC) composes the full set, group subsets and each residual set with explicit credits. The membership comes from the serialised IDs and the credits are verified against the registry. Repeated paths count once. There is no historical meaning assigned to a distance in style space.
2. The native urH-ASA writer learns reversible translations from complete binary truth tables with at most four operations, budget 800 and two rounds. It receives no text labels during synthesis. For each research or actor set G, candidate set E and header set P, the unseen query is `(G ∩ E) ∖ P`. The learned expression is `(g × e) XOR ((g × e) × p)` on binary membership. The reverse writer and direct set arithmetic agree on **150 queries** across the versions. Rejoining the residual, matched entries and two excluded categories reproduces the joint SC plan.
3. **All 142 active records and credits survive**, including source pointers and output roots. The original test also required equality of the full actor vocabulary. That stronger check fails for the active plan alone, because it omits the unused `unknown` actor. I separated the tests and reran the analysis. The original registry retains its pinned SHA-256 digest. Restoring the single unused entry from that registry reproduces its digest exactly. Swapping the ASA proposer and implementer leaves the style vector unchanged and fails the credit check. The correction affected only the registry diagnostics. The five text comparisons, 19 group results and all actor counts were unchanged. No shared SAN implementation changed.
4. The dated text comparisons and the [15 alternative choices](choices.tsv) are my readings of the evidence. The baseline uses the frozen coding of the current preamble. For prior versions I retained the subset whose substantive content was already explicit. The earliest two zeros in the raw results indicate absence of whole matches to the six coded statements. These zeros should never be interpreted as absence of a guiding purpose. The earlier aim of producing simpler reusable features is itself evident in the first snapshot.
5. The choice table pairs each group with at least one decision outside the preamble and a compatible alternative. This is a test of underdetermination. It does not show that the added decisions are mutually independent, historically original or impossible to rediscover. The matching of historical claims to text is interpretive and unblinded. The actors and tags are inputs. No retraining, epistemic p-values or extrapolation to unrecorded work is justified.

### Evidence and reproducibility

OpenAI Codex (GPT-6), 1 January 2027. [Verbatim research question](https://github.com/jutaipal/self-abstracting-networks/blob/cd7320d3f4ec944d2cf71d979272482ab9af0b07/prompts/2027-01-01-san-preamble-decomposition.md). The [input index](INDEX.md) includes evidence for SC, the finite urH-ASA writer, the original experiments and reviews. Native SAN code is pinned by the input commit. Deterministic finite enumeration, no random seed or external model calls. Python 3.12.16, NumPy 2.3.5, ReportLab 4.4.10. The results file SHA-256 is `304080d3174b95f66b0dbfa2c65aab364b00c97c7a2022d970bffe8077169c9d`.

## Reproduction

Use a checkout of the research branch and retain the prompt and experiment Git objects for the optional source check. The local replay needs only this branch. The source-backed replay checks 127 ledger files with 336 spans and the additional 18 December README. I ran it with local copies of the pinned Git objects. All 128 Git blob IDs matched. The JSON includes every residual ID by version, actor and group, the exact label control, link exclusions, witness predictions and writer rules. See [the 15 decision rows](choices.tsv) for their specific ledger IDs.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
nohup python3 benchmarks/attribution/coverage.py > preamble-replay.log 2>&1
nohup python3 benchmarks/attribution/coverage.py --git > preamble-sources.log 2>&1
nohup python3 benchmarks/attribution/brief.py > preamble-brief.log 2>&1
```

## What would change this conclusion?

- **Existing evidence.** Ask an independent reader to classify the dated texts with contributor names and original tags hidden. Report disagreement by decision. Include the entire December snapshot as a separate sensitivity analysis if the intended prior includes its research agenda.
- **Missing records.** Recover early design replies for the H-ASA director, Layer Cake and SC interface. A first proposal in a dated reply could shift individual credit. Another copy of a user-only archive would add little.
- **Counterfactual test.** Randomly allocate matched sessions to the preamble alone, the preamble plus one dated suggestion, or a shuffled suggestion at fixed cost. Hold out related conversations and score rediscovery against a locked rubric and independently tested behaviour. A small pilot could expose an ambiguous rubric. Confirm any effect on unseen tasks before claiming causal credit.
- **Limit.** If tasks or prompts cannot be separated from historical training exposure, the study can measure behavioural similarity, while the original causal contribution stays unidentified.
