# Deriving a composition grammar and one-shot transfer

1 January 2027 · OpenAI Codex (GPT-6, reasoning setting unavailable) · Jussi Taipale
Research branch `urHASA-training-loop` in jutaipal/self-abstracting-networks from 681775e8fdb9a0c48b64242db20891fd00ed2527.
[Report and results](https://github.com/jutaipal/self-abstracting-networks/tree/b9a07ecee750c7ac0d3c60e1d822ff5c66f82c3a/benchmarks/urhasa/grammar_one).

## User prompt, verbatim

> OK, but can urH-ASA and SC derive the composition grammar itself from the data, without being given it? Test one-shot learning on unseen compositions with and without Red Plenty and commit to SAN.

[Preceding experiment](2027-01-01-urhasa-compose-one-adapter.md)

## Research commits in order

- 4a51ab7758c0b86faf538265cb32bc2cf1e17631  Lock blind grammar induction, unseen trees, calibration boundary and counterexample
- 522834e354e87cb07539d649f2ebfb99ac94238d  Freeze SC source observations and induce recursive production sets from blind urH-ASA parses
- e508dae8ae1602b249d07c582febbdfcead94671  Calibrate Red Plenty using only short computations in four disjoint banks
- f349a2d0cf758e0595ce6fef942f1b4363a51102  Archive 16 blind worlds, unseen recursive and branching functions, and negative prior transfer
- 0549aa7712e9c3e4035bc19f9722566716704cd4  Plan blind alias resolution, an independent replication and tests of grammar identifiability
- 3f279cdd74c8589addd42ac35d5050f7e76d549d  Prove the unseen fork obstruction, replay single examples and replicate matched worlds
- 946ba955fe01b4364f553458e5c0ad4faaca813d  Document the learned local grammar, cost of familiarity and unseen fork limit
- b9a07ecee750c7ac0d3c60e1d822ff5c66f82c3a  Illustrate blind grammar induction and the unseen fork limit
