# When should a predictor ask for another measurement?

2 January 2027 · [Plan before test](PLAN.md) · [Previous transfer result](../transfer/README.md) · [Lean](Warning.lean) · [All scores](results/scores.csv)

**A past-only warning was informative but expensive.** At an error tolerance of three raw accelerometer counts it caught 260 of 346 future errors, alongside 2,820 false alarms. Acquiring one more sample on alarms prevented 218 misses and caused 34 new ones. Even with hindsight, 17 cases had no acceptable forecast among the existing alternatives. A strict guarantee is infeasible in this class.

## Kael's Wigner argument

All four new modules at [2b70b665](https://github.com/jutaipal/self-abstracting-networks/tree/2b70b6654fc36895b63c978c6f2c4a09d0b001d0/adversarial_self_abstractor/proofs) compiled unchanged under Lean 4.16.0 with warnings fatal. The [upstream log](kael.log) contains 26 printed dependency checks for 28 theorem declarations including helpers. No printed result depends on an admitted proof. See [source hashes](kael.sha256), [numerical checker](kael.py) and [outputs](results/kael.json).

- [Two languages](https://github.com/jutaipal/self-abstracting-networks/blob/2b70b6654fc36895b63c978c6f2c4a09d0b001d0/adversarial_self_abstractor/proofs/UnreasonableEffectivenessTwoLanguageBalanceTheory.lean). The exact DFT of [5,1,1,1] is [8,4,4,4]. One constant plus one impulse suffices. The general Lean inequality sets both pure costs to N by definition. Independently, the unnormalized DFT of a constant one plus four times the first impulse has DC value N+4 and all other coefficients four. This matched all 1,022 lengths 3–1,024. Changing the amplitudes can cancel either a position or the DC component. A constant or isolated impulse alone needs just one atom in its own basis.
- A support count omits location, amplitudes and representation costs. Kael's third-language inequality adds positive overhead while allowing no reduction in payload. As a control, encode a length-256 constant plus a spike using a 2-bit tag, two 5-bit amplitudes and an 8-bit position. A specialized template for position zero saves the position field. With an illustrative 32-bit template fee it ties at four uses, wins 92 vs 100 bits at five and loses 44 vs 20 at one. Both encodings round-trip. This exhibits the effect of reuse under explicit prices. It gives no unique number of fundamental languages.
- The observer theorem rules out an autonomous update **for the chosen projection** after a collision. [Projection.lean](Projection.lean) constructs two bits where the first projection fails and the second is persistent and editable. Across all 4,096 four-state updates paired with binary projections, all 2,304 failed cases admitted some other nonconstant closed projection. Closure alone does not establish life or adaptation.
- Three inexpensive companion sections reproduced the archived JSON values exactly. The nested synthetic depth test recovered 5/5 planted depths, although it chooses depth on test MDL, so it needs a further untouched set for evaluating selection. The single-lattice experiment recovered hopping 0.996101 for true 1. The structural universe menu assigns 38 bits to its designated baseline under its own coding choices and stipulated viability labels. These checks cover the synthetic, lattice and structural sections only. The biological and zeta-zero analyses were outside this small replay.

## The information limit

[Eight new Lean results](lean.log) and [the projection example](projection.log) distinguish three questions.

1. An exact alarm exists iff the true failure label is constant over histories the observer cannot distinguish. Mixed labels require at least one informative extra binary distinction for the alarm itself. Seeing the label would suffice mathematically. It is unavailable to a causal forecaster. If possible next states for the same history differ by more than twice e, spending any number of bits re-encoding that history cannot cover both.
2. When the old forecast already covers every outcome in the history class, zero additional information suffices. Otherwise assume the extra measurement may be any integer from 0 to 63 and the target may differ from it by up to r. For a b-bit prefix, the worst error is r + floor(2^(6−b)/2). The first width fitting the tolerance is minimal under this contract, by packing incompatible centres as in [Transfer](../transfer/Transfer.lean). At e = 3, r = 1, the minimum is four bits. When r exceeds e this full-range contract is impossible. The observed worst intermediate-to-target change was 21 counts in each split. A useful small r requires independent justification.
3. Charging a conditional gate with model cost m, one flag per decision and q requests at b bits instead of always requesting with model cost a is worthwhile on cost grounds iff m + n + qb < a + nb for n decisions. Compare feasible policies first. The formal price ordering is general. Python enumerates the concrete finite menu and checks every emitted message against the receiver.

## Fresh measured trajectories

[UCI wrist accelerometer collection](https://archive.ics.uci.edu/dataset/283/dataset+for+adl+recognition+with+wrist+worn+accelerometer) · [Pinned recordings](https://github.com/Anjin-Liu/ConceptDriftDatasets/tree/32048078fcdce2f639c882b4d92c2c1d1f019d77/RealWorld/ADL_Dataset/HMP_Dataset/Walk) · [Manifest](inputs.git)

We took the first two walking recordings per represented participant. Six people provided 10,735 training decisions and four different people provided 6,478 test decisions from eight recordings. Tolerances were chosen using development counts. No test signal was used for selection. Each independent forecast request uses three consecutive XYZ readings ending at t. Predict y at t+2 by its current value. Before seeing t+1 decide whether to request a prefix of that intervening y measurement, then forecast by its bin midpoint. All measurements precede the target. The second option shortens the time left before the target by one sample, a real cost beyond transmitted bits.

[urH-ASA](../../../../../../san/hasa/urhasa/experiment.py) composed 12 causal readings from lagged differences, deviations from midscale, single axes and axis maxima. [Training](study.py) optimized warning balanced accuracy over 768 thresholds. A separate search swept 4,615 acquisition policies including all fixed widths, conditional prefixes and no update. No policy had zero misses even on training data. The fallback minimizes misses first, then total price. Each e is a separate forecast service using nested prefixes. We make no joint optimality claim across services.

| e (counts) | Original misses | True alarms | False alarms | Balanced accuracy | Misses after alarm + full reading | Misses after priced fallback | Always full misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 346 | 260 | 2,820 | 64.6% | 162 | 103 | 103 |
| 6 | 27 | 15 | 919 | 70.7% | 18 | 9 | 8 |
| 12 | 4 | 3 | 931 | 80.3% | 4 | 4 | 3 |

At e = 3 the warning triggers when any axis changed by at least three counts since t−2. Its precision is 8.4% versus a 5.3% base rate. It reduced misses on all eight held-out recordings. A simple last-y-change trigger left 333 misses. At e = 6 and 12 the selected warning used only the y change since t−2. The largest apparent balanced accuracy rests on just four events. Of 39 circular label shifts within training records with selection repeated, 2, 12 and 5 learned alarms respectively tied or beat the observed test scores. These are diagnostic controls. The few people and highly overlapping windows limit inference.

### What the bits buy

The [literal program](wire.py) costs 6,400 bits including a 32-bit length under a shared Python runtime. Constant models add 8 bits and conditional ones add 24. The protocol sends the current six-bit value per forecast, plus one flag for a conditional request and the requested prefix when triggered. The sender already observes three past vectors. This bounded-error MDL convention charges the deployed algorithm, parameters and messages, excluding sensor hardware, training, latency and lossless target residuals. It assumes independent requests without receiver history. Group totals pay the model once. Each individual-file row also includes a standalone model cost and should not be summed.

| e | Alarm + full reading, total bits | Priced fallback, total bits | Fallback extra per step over no update | Hindsight minimum misses |
| --- | ---: | ---: | ---: | ---: |
| 3 | 70,250 | 84,144 | 6.000 | 103 |
| 6 | 57,374 | 81,152 | 5.538 | 8 |
| 12 | 57,374 | 52,166 | 1.064 | 2 |

No update costs 45,276 bits. At e = 3 the warning service costs an extra **3.855 bits per step**, saving 13,894 bits versus always updating but incurring 59 more misses. At e = 6 always sending five bits in hindsight achieved eight misses at 77,666 bits, beating the training fallback. At e = 12 that fallback prevented one miss and introduced one. None of these prices is sufficient for strict compliance.

The [post hoc audit](results/audit.json) found 18 test histories present in training. Two test histories had mixed failure labels at e = 3. The best arbitrary per-record choice between persistence and all prefixes still leaves 17, 3 and 1 unavoidable misses. This last bound applies to the offered predictions only. The recorded histories showed no contradiction greater than 2e for arbitrary fitted outputs, so a different predictor remains plausible.

## Reproduction

Use the research checkout, a second SAN checkout at 2b70b6654fc36895b63c978c6f2c4a09d0b001d0 and the data mirror at 32048078fcdce2f639c882b4d92c2c1d1f019d77. From this directory run with Lean 4.16.0, Python 3.12, NumPy 2.3.5 and SciPy 1.17.0.

```sh
nohup sh verify.sh /path/to/kael-checkout /path/to/HMP_Dataset/Walk > replay.log 2>&1
```

The [verification script](verify.sh) checks inputs, rebuilds Lean dependencies, repeats selection and [evaluation](evaluate.py), and compares all output bytes. [Frozen choices](results/frozen.json) and [shift seeds](results/shifts.json) were committed before test scoring.

**Goal** — Buy the least information that actually averts a miss. **Where I stopped** — Every offered prefix can fail together. **Clues toward a solution** — Failure detection and rescue differ, especially when the new reading worsens a good forecast. **Likely unlock** — Predict the conditional benefit of another sensor or predictor. **Smallest discriminating experiment** — Freeze an extra-axis forecast and a cost-matched always-update alternative, then compare on independent people without moving the decision time.

OpenAI Codex (GPT-6) · CPU only · [Prompt archive](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-02-warning.md)
