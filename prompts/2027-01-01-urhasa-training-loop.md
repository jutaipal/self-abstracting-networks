# Fixed graph training and one-example reuse

1 January 2027 · OpenAI Codex (GPT-6, reasoning setting unavailable) · Jussi Taipale
Research branch `urHASA-training-loop` in jutaipal/self-abstracting-networks from 7dc34b3f16b6aff55be9ed38c29281b449f0ef72.
[Report and results](https://github.com/jutaipal/self-abstracting-networks/tree/0bba98e02d6df2c205dac132d0d1d875520a0c2a/benchmarks/urhasa/loop).

## User prompts, verbatim

> but does urH-ASA and SC make graph more powerful, or does it need to be used to reformat or build a larger graph? and can urH-ASA and SC be incorporated directly to the training loop, perhaps with the hypersphere / oval noise subtraction?

> OK, try this

> will this now one shot learn if the related abstraction is there, so red plenty stuff helping fast abstraction?

[Preceding experiment](2027-01-01-urhasa-primitive-induction.md)

## Research commits in order

- c4171bd20de8ad501945d36923515bcd7bbb4f25  Freeze fixed-graph revision and one-shot abstraction transfer tests
- 94af0767bf744505661911688c8fffd1803a4193  Integrate SC residual proposals, urH-ASA table compilation and covariance screening between gradient phases
- 9359770b69458d7bcfa976a17d52374863676ae7  Freeze all fixed-budget graphs, gradient histories, revision decisions and transfer protocol
- 7fd823675f9ea611d13e14486aefeef17bc25ac9  Lock disjoint shifted scoring and exact recovery diagnostic on deployed weights
- 32fc79516cf9e9753cc8957ae3222e45a736a107  Retain shifted scores, dense and shuffle failures and the tied noise ablations
- d1f73c340e0d6402761f741e0cd910192a4a7c17  Separate one-example sign selection from anonymous rule identification and Red Plenty calibration
- 8e89efe5d0b8fe05038d65e223eb48e67d7e0e56  Archive one-label and few-label episodes, calibrated priors and shuffled controls
- 5206d474eb12cf3827428547a164737bceb62352  Specify active second observation and unreliable-library stress after one-shot results
- 0c6d5841158e8747a6946c7f1be495645cdcee17  Test informative second examples and stress Red Plenty against changes in prior reliability
- 744b136d9bffa95d1ca3d9462223755b291901f7  Specify independent-replica covariance check on fresh seeds
- c156fe8232b62cb33be6a34a20fe702c08bc9979  Run matched spherical and oval gates on disjoint replica projections
- 4f358347a52b6deee6bd659bcf6f0c1b0a6d710f  Keep disjoint replica projections, negative gate comparison and checkpoints
- 352af30fdb9d9ec26abb91da178c598cab03ff0a  Test one active label for identifying a hidden rule with its polarity retained
- a03023fa1f15f9c2e5176def123bdef5ef704450  Report the role of prior knowledge, calibration and one active question with exact replay
- 0bba98e02d6df2c205dac132d0d1d875520a0c2a  Illustrate one-label identification and prior reliability, align reported RMSE precision
