# One-shot composition adapter repair and verification

1 January 2027 · OpenAI Codex (GPT-6, reasoning setting unavailable) · Jussi Taipale
Research branch `urHASA-training-loop` in jutaipal/self-abstracting-networks from 86c66f609dfcb7be48e1aedef946e6b544a97f25.
[Report and results](https://github.com/jutaipal/self-abstracting-networks/tree/681775e8fdb9a0c48b64242db20891fd00ed2527/benchmarks/urhasa/compose_one).

## User prompt, verbatim

> Yes, fix the adapter and rerun

[Original experiment](2027-01-01-urhasa-compose-one.md)

## Research commits in order

- 5f6639da95aed84ac912b270981bff13b2386680  Repair UR-ONE-01 formal negation, mixer dimensions and standalone SC record loading
- 1e59f1af99fc371b88079b068a10b22c4e8438d1  Replay both experiments with the symbolic adapter and match the UR-ONE-02 confidence boundary
- 681775e8fdb9a0c48b64242db20891fd00ed2527  Verify UR-ONE-01 and UR-ONE-02 on 5,757 target operations and archive adapter reruns
