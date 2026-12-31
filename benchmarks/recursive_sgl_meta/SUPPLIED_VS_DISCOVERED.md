# Explicit Supplied vs. Discovered Capability Ledger (`recursive-sgl-meta-learner`)

To prevent any ambiguity between what the human/author supplied and what the system actually learned or discovered, every component is classified strictly below.

| Capability / Component | Classification | Exact Details |
| :--- | :--- | :--- |
| **Elementary Level-0 graph-field operators** (`id`, `nbr_sum`, `nbr_mean`, `nbr_max`, `nbr_diff`, `not_mask`, `and_mask`, `or_mask`, `mul`, `sq`, `sin_elem`, `hodge_curl`) | **SUPPLIED** | Fixed typed execution substrate; never claimed as invented from scratch. |
| **Auxiliary memory register mechanism (`reg_2`), active query oracle interface, and bounded Ridge/MLP neural residual head** | **SUPPLIED (Capabilities)** | The *mechanisms* are supplied as selectable substrate options; **WHEN** to invoke each mechanism on opaque tasks is **LEARNED** (not hardcoded!). |
| **All-in field-work cost meter** (`setup + search + query + memory + neural`) | **SUPPLIED (Measurement)** | Independent fixed accounting ledger charging every operation honestly. |
| **Operator search ordering (`L1_OrderRule`)** | **LEARNED / DISCOVERED** | Bigram & unary operator transition weights learned purely from source-task solutions (charged to `setup_cost`). |
| **Level-1 & Level-2 recursive macro compositions (`L1_Macro`, `L2_Gated`)** | **DISCOVERED** | Subgraph call templates mined from solved source programs via MDL compression + **learned branching-bloat gate**. |
| **Language-writing rules themselves (`WritingRuleLearner`: promotion threshold, branching-bloat penalty $\lambda_{\text{branch}}$, and representation-switch trigger)** | **LEARNED** | Learned via cheap held-out cross-validation on source tasks (charged to `setup_cost`!) rather than hand-tuned constants; tested against un-gated `Naive_Nested_L2` and fixed rules. |
| **5-Way Meta-Remedy Policy $\pi_{\text{meta}}(\text{evidence})$** (deciding when to change representation, introduce memory, acquire query, increase search, retain neural residual, or abstain on noise) | **LEARNED** | Lightweight logistic/ridge meta-classifier trained ONLY on opaque internal evidence vectors from disjoint training tasks (`setup_cost` charged in full!), evaluated on genuinely unfamiliar held-out tasks under opaque IDs `T01..T08`. |
| **Hypersphere subtraction discriminator** (structured global noise vs. rare localized genuine signal vs. weak complementary pair) | **SUPPLIED RULE / LEARNED THRESHOLD** | Uses explicit spatial-coherence + excess-kurtosis + joint `val_confirm` test (no oracle labels). |
| **Exact distinguishing probe graph synthesis (`F3_AmbiguousRival`)** | **DISCOVERED (Per-Task)** | Automatically synthesizes a candidate probe graph maximizing disagreement between surviving observationally equivalent rivals (e.g. `once` vs `repeat`, or `sum` vs `mean`). |
