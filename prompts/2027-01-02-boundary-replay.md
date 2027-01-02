# Selective graph reconstruction

2 January 2027 · Codex, GPT-6 · reasoning level unspecified · math-graph-rank-splits.

## User request

> OK, can urH-ASA now learn the boundaries from the data itself and reconstruct the graph only where needed? Test whether this beats direct float32 coding at full MDL, including the fallback, without losing predictive power.

[Prior question and boundary diagnostic](2027-01-02-compositional-boundary-audit.md). The user specified learnable boundaries, selective reconstruction, the complete fallback cost, the direct float32 comparison and preservation of predictive power. The agent selected the term search, input partitions, precision schedule, held-out checks, numerical and empirical safeguards and control comparisons. The contrast follow-up occurred after the first shift test. [Results](https://github.com/jutaipal/self-abstracting-networks/tree/d690c34f0b72f9bcd9d31f2150995d3bbc6a055d/benchmarks/boundary_replay).

## Research commits

- Base `8359b7aa9a1330e685f67fc6c177b5989bb27fb3`
- Protocol `493480611f21090c0b1b1b9582f1058af4d5fe3a`
- Learned expressions and thresholds `7180efe61c492a0dcacf76163b999a7acf2abf9d`
- Reference archives `767b246eea803bde8b196a97674509870574062d`
- Primary results `0c13c6d5af68c46be9c46a817e0f0666ce198b7f`
- Follow-up design `d9e1a8345c96208af244b34754389a2ea54de7c0`
- Frozen empirical check `9d78694b2c415291054e5535440f191f1f7c0b5f`
- Stress tests `8160d0400f8e47183af00f94bf4fb18e707b60fd`
- Compact packets and verification `4d0cf538fffe5fc2fbe564aec64bade3ee32cd54`
- Illustrated brief and technical report `d690c34f0b72f9bcd9d31f2150995d3bbc6a055d`
