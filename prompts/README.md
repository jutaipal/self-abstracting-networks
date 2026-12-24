# User prompt archive

This branch preserves research instructions for the self-abstracting-networks project, separately from the scientific branches. Archive extended on 2026-12-19. It includes the pre-existing mechanism-resolved recursive-accessibility archive without modification.

**Coverage: 11 indexed conversation groups, 166 recovered prompt records.** These are partial records, not a complete account-level ChatGPT export. Some old conversations exceed the accessible context. Only project-relevant user messages are included; assistant responses, unrelated conversations, hidden instructions, and attachment bytes are not included.

| Conversation / local archive | Prompt records | Recorded timestamps | Marked fragments | Files |
|---|---:|---:|---:|---|
| Neural Network Rewiring | 10 | 5 | 2 | [Readable](2026-12-02-neural-network-rewiring/README.md) · [JSON](2026-12-02-neural-network-rewiring/prompts.json) |
| Repository recovery and continuation | 1 | 1 | 0 | [Readable](2026-12-12-repository-recovery/README.md) · [JSON](2026-12-12-repository-recovery/prompts.json) |
| Review GitHub Progress | 8 | 0 | 1 | [Readable](2026-12-14-review-github-progress/README.md) · [JSON](2026-12-14-review-github-progress/prompts.json) |
| Motif Clustering Summary | 11 | 0 | 0 | [Readable](2026-12-15-motif-clustering-theory/README.md) · [JSON](2026-12-15-motif-clustering-theory/prompts.json) |
| AI Self Improvement Safety | 14 | 0 | 0 | [Readable](2026-12-16-research-direction-review/README.md) · [JSON](2026-12-16-research-direction-review/prompts.json) |
| Mechanism-resolved benchmarks and recursive statistical accessibility | 25 | 13 | 1 | [Readable](2026-12-17-mechanism-resolved-recursive-accessibility/README.md) · [JSON](2026-12-17-mechanism-resolved-recursive-accessibility/prompts.json) · [Continuation](2026-12-17-mechanism-resolved-recursive-accessibility/continuation.md) |
| Reachability, transfer, nonlinear composition, mechanism benchmarks and homology leakage | 20 | 2 | 0 | [Readable](2026-12-17-reachability-transfer-homology/README.md) · [JSON](2026-12-17-reachability-transfer-homology/prompts.json) |
| CNN scaling controls, the staircase trap, homology leakage, opening-paragraph wording and the PFM-initialised CNN | 43 | 37 | 0 | [Readable](2026-12-17-cnn-scaling-trap-leakage/README.md) · [JSON](2026-12-17-cnn-scaling-trap-leakage/prompts.json) |
| Overnight task sharing on Mac | 6 | 0 | 0 | [Readable](2026-12-19-overnight-task-sharing/README.md) · [JSON](2026-12-19-overnight-task-sharing/prompts.json) |
| DREAM research continuation | 11 | 0 | 0 | [Readable](2026-12-19-dream-research-continuation/README.md) · [JSON](2026-12-19-dream-research-continuation/prompts.json) |
| Compute accounting, STARR-seq leakage stress tests and gradient-weighted designs on MR001 | 17 | 1 | 2 | [Readable](2026-12-23-weighted-credit-leakage-stress/README.md) · [JSON](2026-12-23-weighted-credit-leakage-stress/prompts.json) |

## Provenance and model settings

- Archive IDs are descriptive local identifiers, not original ChatGPT conversation IDs. Known conversation titles are taken from recovered context; otherwise a descriptive title is assigned.
- Dates and UTC timestamps are recorded only when recoverable. The dates in folder names indicate an associated conversation date, not verified timestamps for every prompt.
- The 2026-12-17 CNN-scaling archive is from a Claude session (Opus 5.5 and Opus 5) and its times come from that session's own message headers, so they are accurate to the minute rather than recovered; its prompts were transcribed live rather than from an export.
- GPT-6.2 is the model at creation of the new archive, not an assertion that it handled all historical turns. Historical per-turn model and reasoning-effort settings are unknown unless independently verified. The research-direction review includes a user's explicit report of High at one point.
- Status distinguishes visible verbatim text, recovered quotes and incomplete fragments. Recovered excerpts have not been independently checked against a raw account export. Repeated short continuation prompts are preserved when present rather than deduplicating by wording across chats.
- An earlier archive may use its own provenance fields and status vocabulary; preserve its original record.

## Extending this archive

For complete provenance, use a user-provided conversation export or independently verified conversation records. Match by original conversation ID and message ID when available; otherwise compare prompt text, timestamps and neighbouring turns before merging. Keep existing archived source files, label incomplete excerpts and unknown values, and do not assign model settings based on account-level usage statistics. Do not import unrelated private chats into this research repository. If exporting all account data, extract the project conversations first.

The scientific records are in the main, formal-fog-theory and mechanism-resolved-benchmarks branches. These prompts record research intent and instructions, not verification of scientific claims.
