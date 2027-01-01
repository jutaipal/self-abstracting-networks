# Prediction of interaction residuals from partial responses

1 January 2027 · Codex, GPT-6 · reasoning level unspecified · research branch math-graph-rank-splits.

## User request

> OK, can you now use urH-ASA to predict the interaction residuals from the responses to the parts alone, after correcting for the fixed bias, and test whether this beats direct float32 coding at full MDL without losing predictive power?

See [previous study and prompt history](2027-01-01-continuous-interactions.md). The user specified the prediction target, restricted information, fixed correction, description length comparison and preservation criterion. The agent selected the numerical adapter, search space, readout, coding scheme, controls, shifted-view follow-up and illustrations. [Results and reproduction](https://github.com/jutaipal/self-abstracting-networks/tree/a345e57641267919abf4848cdbb8a4d00723534f/benchmarks/part_residuals).

## Corrections

Agent question for PRS-01

> My new calibration loader tried to open the plain JSON dictionary as gzip. Your coding instructions ask for approval before fixes. May I correct the loader, add a round-trip test and rerun? The frozen dictionary and donor results are unchanged.

User reply

> Yes, correct the loader and rerun

Agent question for PRS-02

> A separate synthetic round-trip test caught a length error in my new C encoder. It used the remaining symbol count after the loop instead of the original count. May I fix that too and verify exact decoding before scoring the networks?

User reply

> Yes, fix both and verify

## Research commits

- Baseline `010c79bc827f408ed91588555f237597a4ca80ae`
- Protocol `f86456cc27e5106bf7c0dc6ac3c93e3770f7f9cf`
- Donor discovery and dictionary `af58678a7e801d64ad2d535ad4f4e23c3d6d064b`
- Initial implementation and incident log `d0a7a60cc8786e5c7ab60b08327f0a79fee48f16`
- Approved corrections and tests `aa8c72a54a032b93017efbfe848607a2270582ac`
- Prediction measurements and description lengths `23f66a20f9bd027e423897aca518c4ed1ec35a60`
- Trained streams `df0740fe556c402c3e33ea9626c08edcb5e61a4a`
- Exchanged streams `5f062c63cab97f343cd180dc31e8e2540e3eabee`
- Shuffled-label streams `726d5eee3795ca41de948671e7393fb5d5737c99`
- Restricted readouts and PFX1 `86d2cbea5fdfedffe13a3eabf19cd46eeb87438b`
- Independent replay, controls and crossover test plan `72d642492a9f028a5be1590a3a8bf14cf8e24c46`
- Correlated views and product comparison `0a1ee607991c758a70640e4d87de00f01d57dfb3`
- Technical report, illustrated brief and research index `a345e57641267919abf4848cdbb8a4d00723534f`
