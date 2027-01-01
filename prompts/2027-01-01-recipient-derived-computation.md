# Predicting computations from decoded recipient weights

2027-01-01 · Codex, GPT-6 · Reasoning level unspecified · math-graph-rank-splits

## User request

OK, can you derive the transferred computation from what is already encoded in the recipient itself, and test whether it now beats local residual coding and shuffled controls at full MDL without losing predictive power?

## Decoder review

Question asked during the study

> The main codec passed. A separate compact decoder I wrote to measure the one-time cost of shipping the algorithm stopped because I missed a matrix transpose. May I correct that line and verify its output against all the saved models?

User reply

> Yes, correct it and verify all models

## Research commits

- Baseline `2f86e2de5505b852da0f56ef49a6a4b37359796b`
- Frozen controls and compression protocol `e5d66599ab5bfa7bc223a792e8fa38c7ece0b241`
- Frozen new fits and split manifest `4bcd5c6381f00ac3fbb2a1a44f4a826db3fae265`
- Causal codec and regression tests `35c3c27b6b420eafcdd73efda17303650f49b273`
- Scoring, controls and ablations `bab311c60a1b07f8d2878a87c5fe8df3f116135a`
- 75201–75204 programs `f66771df771c319ab8f7ee1db166aa0e99c63f40`
- 75205–75208 programs `482e47bcbe3d4e76ad3ec938eb9c9c2c153a5886`
- 76201–76204 programs `21c721ec43a7fd59cc5924771a66837c1e942798`
- 76205–76208 programs `35ccdf0200596eece5d5262caa658dc0dc73adb4`
- 77201–77204 programs `03df0f55b9cb68f6ee1f1002799b3d4d455b0f12`
- 77205–77208 programs `9be4c904ee6e192eb57ead6947772e3b709b1b31`
- 78201–78204 programs `d9da0b620011a2c7d3b6de2c85247cf8357b2cab`
- Matched training durations, fine controls and reference cost `b23abfb15061b9633deed57f4f3de2ca6d819777`
- RC-01 compact decoder and full program audit `afd45e319bce278f3fa97e22d83672b69af7b93d`
- Two-part archive including decoder `647ed0dfd2c7d007492031afa682240b20112a49`
- Technical report, brief and discovery measurements `a3125e88d2c658ca9f915c8a75828823fbb8c32f`

[Study at the reporting commit](https://github.com/jutaipal/self-abstracting-networks/tree/a3125e88d2c658ca9f915c8a75828823fbb8c32f/benchmarks/recipient_transfer)
