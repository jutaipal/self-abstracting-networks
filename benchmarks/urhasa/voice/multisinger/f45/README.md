# Can a vowel score notice a missing consonant?

1 January 2027 · [F45_voice.pdf](F45_voice.pdf) · [Brief source](brief.py) · [F45 principles and proofs](https://github.com/jutaipal/reasoning_helper/tree/ace3d40be9ff358c473d6fb1d9c1eb1ce773cb7d) · [H-ASA interface](../../../../../docs/F45_TASK_CHECKS.md) · [Plan before execution](https://github.com/jutaipal/self-abstracting-networks/commit/8015f3bff621aa2a1b8bfca6afef44cd173f6c4e) · [Locked predictions](https://github.com/jutaipal/self-abstracting-networks/commit/81838441afd67e444c9aecd86d12cc8b1def4a89) · [Prior failure UR-S02, F45-01 and F45-02](../../../../../BUGS.md)

**The new detector discovered the first eighth of the recording without being given a location or phonetic labels. It flags a loss of local spectral movement. A low score can also occur on genuine syllables.** The test is retrospective. The experimenter already knew the failure and the 70 archived model judgments. No new listening or synthesis quality claim.

## What the old evaluation discarded

[observer.py](observer.py) compares whole changes, local replacements and order swaps of exactly the same frames before scoring. Replacing the first eighth with the recording's temporal median left the old representation exactly unchanged on all 70 donor units. So did replacing the last eighth. The observer alone cannot tell which discarded region matters. Its middle-window median and the privileged reference row were designed to measure a vowel. The generic F45 diagnostic triggered for 70/70 sequences challenged for full sensitivity, versus 0 failures for the identity representation and identity readout. These are sensitivity controls, not evidence that every transformation should change the vowel.

On 240 actual PCM edits, muting 30% produced 95 exact 70-dimensional collisions. The other 145 changed the representation without changing the decision. Muting 50% changed all 240 representations and zero predicted vowel labels. The original 214 hits survived both. Differences from the frame intervention include the recording-wide energy floor and overlapping frames. These are repeated edits of 60 source clips, not 240 independent recordings.

[observer.json](observer.json) stores names in iteration order. Frame rows give bank, row, vowel, diagnostic flags, aligned outcomes and failed identity probes. PCM rows give bank, row, source, target, correct vowel and two pairs of failure stage and RMS spectral shift. Exact equality precedes tolerance. The full scalar distances are in [the earlier audit](../sharing/audit.json).

## What was discovered

[detect.py](detect.py) uses all 35 natural units in each of Matteo and Yin separately, including five isolated vowels. Prior segmentation, the log spectral front end and temporal alignment are supplied. The model receives shuffled 64 by 70 arrays and anonymous grouping IDs. It sees no filenames, vote, requested phoneme, location, task-specific feature, or table of expected changes. SHA-256 file groups prevent treating five units in one Matteo source as five independent files. The two sources have 7 and 35 file groups respectively. Reference files are disjoint across banks. The known donor banks also supplied the old synthesis. Martin has no matched recorded consonants here.

`UrHASA.discover_f45` searches all 14 aligned bins at resolutions 2, 4 and 8. For each, compute RMS distance from the bin's median spectral shape to the full trace median, take a median per source and then across sources. Select the largest score. Compare to the largest score under each of 999 circular phase randomisations, one shift per source, +1 correction. Significance is conditional on phase exchangeability. Aligned boundaries, release envelopes or trimming alone could reject this null. The two bank results are reported separately. A reference threshold halfway between the winning score and the median of its peers is a heuristic. It has no prescribed false-alarm guarantee.

| Fit bank | Bin | Max-adjusted p | Reversed bin | Randomised p | Threshold | Flags on other bank's isolated vowels | Flags on other bank's genuine CVs |
|---|---|---:|---|---:|---:|---:|---:|
| Matteo | 1/8 | .009 | 8/8 | .958 | 3.5364 | 5/5 | 0/30 |
| Yin | 1/8 | .001 | 8/8 | .858 | 5.1131 | 5/5 | 11/30 |

Both phase-randomised controls abstained. The control experiment in [controls.py](controls.py) ran after locking the real panel. Independent Gaussian series gave 3/128 alarms at nominal 5%. Adding a pulse to a uniformly random eighth gave 128/128 exact hits including phase selection. [Raw trials](controls.json) use seeds 45100–45227 with +10000 for 199 null draws per trial. These calibrate a toy null only.

## Test on actual deficient singing

[grade.py](grade.py) verifies all clip hashes and the [frozen predictions](predictions.json) before joining [historical votes](../sharing/joint.json). No detector consumes those votes. Full [grades](grading.json) include indices, names of banks, error counts and rollback decisions.

| Frozen rule | Martin renders flagged | Of 11 wrong or absent | Of 3 explicitly absent | Of 1 correct |
|---|---:|---:|---:|---:|
| Matteo | 11/12 | 10/11 | 3/3 | 1/1 |
| Yin | 12/12 | 11/11 | 3/3 | 1/1 |

The two rules grade the same 12 clips, made from two vowel carriers. Always flagging would match the Yin row. This test alone does not establish selectivity. Use the intact and blank cross-bank controls above. Neither a low score nor a large score identifies the intended consonant.

For each of 12 earlier CV edits and its cut counterpart, the other bank's rule flagged the cut. The operational gate requires a reliable starting point. It vetoed 11 reductions and withheld approval for one already weak original. The vowel listener accepted 9/12, the combined gate accepted 0/12. Of six original edits with both sounds correctly heard, the old rule accepted five cuts. The new rule vetoed five and abstained on one. These are matched archival interventions. The reversible XOR detail exists to exercise the real rollback path, with no storage gain claimed.

**Identity remains unresolved.** After freezing predictions, remove isolated vowels, centre each vowel across onsets, average over vowels and take cosine agreement of flattened cross-bank signatures. Permute the six identities as whole five-vowel rows, enumerating 720 bijections. Agreement in the selected region was 0.417 (one-sided p = 108/720), in the remainder −0.249. The difference 0.667 ranked 46/720 (p = .064). Both fits selected the same region, giving one comparison. A replicated location does not establish shared phoneme identity.

**Disproved** — An unchanged vowel decision certifies that all requested sounds survived. **Deferred** — Automatic identification or a reliable universal cutoff. Revisit with new singers, duration-matched intact versus absent and wrong-onset pairs, and independent human transcripts. Use the current scores for review. Leave production acceptance opt-in.

## Reproduction

Use the [same MIT releases](../sources.json) and [sharing replay and audit](../sharing/README.md) to populate the bank and audit directories, including check-00.wav through check-11.wav. Do not redistribute source clips. Tested with CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and single-threaded BLAS. Exact file comparisons assume this environment. The scripts fail on different source digests or changed model bytes.

```bash
p=benchmarks/urhasa/voice/multisinger/f45
nohup bash "$p/replay.sh" /path/to/banks /path/to/sharing-audit /tmp/f45-test > f45.log 2>&1
nohup python -m unittest discover -s tests -p 'test*45*.py' > f45-tests.log 2>&1
```

All four result files reproduced byte for byte. Tested 70 local urHASA unittest cases including three saved-model checks and two result regressions. H-ASA passed eight targeted cases. The H-ASA and urHASA contrast, adviser and perceptual gate implementations matched byte for byte. No raw audio, new dependencies or changes to the legacy synthesiser.
