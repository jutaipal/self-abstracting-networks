# Paired observations and missing-rule recovery

1 January 2027 · OpenAI Codex (GPT-6, reasoning setting unavailable) · Jussi Taipale
Research branch `urHASA-training-loop` in jutaipal/self-abstracting-networks from 6a179724e0ddca567b2c245f269c93e796e34c22.
[Report and results](https://github.com/jutaipal/self-abstracting-networks/tree/cf55836041efd4cb953c52fedc864cf9564e9d6b/benchmarks/urhasa/grammar_one/paired).

## User prompt, verbatim

> OK, go on

[Preceding experiment](2027-01-01-urhasa-open-pair-exceptions.md)

## Research commits in order

- ffc1be80c6d42f3794cc9b093b25e2001d3effb9  Freeze paired removal design, reset and persistence controls and missing-rule acquisition tests
- 6d97359f3bf4a1d93cef0cc69b921c86854021e8  Freeze triple readers, paired tests for 94 observations and two-stage acquisition controls
- 4805448c47a51c0cdaf429251150b3ad80917c5d  Verify matched and reset-aware control readings and freeze 100 paired acquisition orders before scoring
- 87b75ba00a81dba2e1390e4eeaadb52c72de2ca8  Preserve missing-rule outcomes and expand the paired test to unrestricted changes
- 5a1c41ce70bfc4ae244c553215594f6451cfa61c  Generalise beyond two altered responses and record stopping rule failures under broken pairing
- 3160867f55a0d32aeb3d4b79cccb723af5ce83bd  Test baseline consistency and rollback, exhaust paired controls and add replay audits
- cf55836041efd4cb953c52fedc864cf9564e9d6b  Report paired tests, reset limits and checks for mismatched evidence
