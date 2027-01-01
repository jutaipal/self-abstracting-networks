# Singing consecutive syllables with a reversible voice model

1 January 2027 · [Study plan](PLAN.md) · [Synthesis plan](JOIN.md) · [Comparison](COMPARE.md) · [Scored outputs and audio hashes](decisions.json) · [Vela vowel study](../recovery/README.md)

**Use supplied consonant and vowel identities for the singer when available. Use urH-ASA to propose identities on unlabelled material and H-ASA to decide how much detail to keep.** In this pilot, all 1,536 adjacent vowel contexts were compatible under either inventory. The inferred inventory sometimes provided the wrong consonant. Both paths use the same synthesizer and H-ASA veto. This comparison measures the benefit of known labels, so it cannot establish which entire framework is better developed.

## Voice and material

Vela's original sung source has only sustained vowels. These exercises use a different singer, **Milk by Xepheris**, in a research [vowel–consonant–vowel synthesizer](synth.py). See the [creator's voicebanks](https://xepheris.wixsite.com/milk/voicebanks), [pinned Japanese source and terms](https://github.com/oxygen-dioxide/milk-ja/tree/b69310d792e2c3cc692c942f29129bf90a02898e) and [VCV background](https://www.utau.us/vcv.html). Use an authorized local copy for noncommercial research and keep the bank unchanged. No raw voicebank audio is distributed here. The WAV exports credit Milk by Xepheris and contain new phonetic exercises assembled with phase alignment and optional low-rank resynthesis.

Each of 96 distinct recordings repeats one consonant across a vowel pattern. The panel covers k, m, n, p, r, s, sh and t. F3 and A3 supply 48 training rows using aaiauea, iiuaeie and uuioaoi. The 16 eeuoeoo rows at those pitches and the 16 D4 rows informed development. Only the final 16 G4 rows were held back through feature selection. The D4 and G4 panels each contain aaiauea and eeuoeoo. All share a singer and recording protocol. Higher pitch transfer within this bank is the most this design can test.

## What was inferred

- [Timing](consensus.py) uses recurring acoustic changes under a rhythmic repetition prior. Two detectors compare low-frequency voicing and mid-frequency resonance. The bank's offset plus preutterance serves as a check. After development, 558 of 560 marks in the first 80 rows matched within 60 ms, with 561 detections. The G4 result was 111 of 112 with 112 detections. The references informed development, and the renderer uses inferred positions.
- [Frame descriptors](discover.py) include overall statistics, marginal occupancy of 12 acoustic states and ordered overlapping 2-, 3- and 4-mers at 10 ms intervals. Each recording starts a new sequence. The [first model](first.json) recovered only three groups, split largely by pitch, and abstained on all 32 development rows.
- [Recursive induction](hierarchy.py) centers each family within pitch and vowel-pattern panels and adds release and aligned trajectory features. It calls [UrHASA.primitives](../../../../san/hasa/urhasa/primitives.py) recursively on two views that differ in their trajectory weight. These views are correlated. Grouping receives no consonant names, but panel membership and shared alignment are supplied, and names were inspected during development. Held-out centering uses other rows in the same panel. This is a transductive batch test. The release weight was set to 1 before G4.
- The [hierarchy](hierarchy.json) found eight leaves. Majority naming matched 46/48 training rows, with one p grouped with t and one t grouped with k. The new pattern at familiar pitches scored 15/16 and D4 scored 16/16. At G4 it gave 8/8 on the familiar pattern and 6/8 on the new pattern, abstaining on s and sh. One of 40,320 permutations of group names shared across the two G4 panels reached 14 correct. This conditional check cannot remove shared-singer dependence. At G4 the nearest global model got 11/16, global plus k-mers 10/16, shuffled order 12/16 and the full nearest model 13/16. Order alone did not improve identification.
- [Vowel contexts](nuclei.py) check every training index against the earlier fit, every path and digest against the [manifest](manifest.json), and every WAV digest on disk. All 48 passed. One row had eight detected events instead of the modal seven. The remaining 47 supplied the synthesizer. Two pitch-derived views of 21 aligned positions yielded [five groups](nuclei.json). The 329 repeated slots were pure by vowel within training. They are repetitions of those positions, so there are no 329 independent validations.

## Comparing the same path search

The six [primary requests](paths.json) switch consonants at every position. Each asks for a pitch and seven consonants. **The solver chooses the vowels.** It preserves a real sung transition through a consonant, joins inside a sustained vowel and adjusts phase within 12 ms in a 100 ms overlap. Across the whole path the solver minimizes spectral differences, optionally adding 0.08 times the average conditional cost in bits for all six crossing k-mers and a penalty of 3 per context mismatch. The fixed path gets real consonant and vowel labels. The learned path uses post-fit consonant names and inferred vowel groups.

The table counts [256 additional requests](more.json), 128 per pitch with 255 unique pitch–string pairs. Exact requires all seven source consonants and six adjacent vowel identities to agree. These are checks against source metadata over a shared bank. They do not measure what a listener hears.

| Path | Compatible joins / 1,536 | Correct consonants / 1,792 | Exact / 256 |
|---|---:|---:|---:|
| Random, inferred consonant | 368 | 1,730 | 0 |
| Spectral match | 1,503 | 1,775 | 208 |
| Add ordered k-mers | 1,524 | 1,774 | 227 |
| Add inferred contexts | 1,536 | 1,774 | 239 |
| Use supplied identities and contexts | 1,536 | 1,792 | 256 |

[Whole-render distribution check](distribution.json) compares the six selected exercises to the 16 E-initial F3/A3 recordings. Jensen–Shannon divergences in bits at k = 1 through 4 were 0.202, 0.236, 0.276 and 0.318. The 39 within-recording shuffles preserved the marginal exactly and averaged 0.608, 0.812 and 0.932 at k = 2 through 4. Random joins had a lower 4-mer divergence of 0.283 even though every random control sounded spliced. This aggregate statistic is sensitive to the phonetic mix and cannot certify naturalness. The solver uses local crossing costs. It does not optimize this post hoc distribution check.

## Hearing the loss of detail

One model listener knew the inventory and exercise format. [Shuffled votes](votes.json) were frozen before reading the [key](key.json). Five of six primary path pairs were identical. Identical PCM shared a vote, leaving 40 clips. The rule required plausible human sound and at least five consonants in their requested positions. A full-detail veto would abstain. [H-ASA](../../../../san/hasa/perceptual.py) tried decreasing frame ranks, stopped on the first veto and kept the last accepted version. Each reduced waveform had to match the rated digest and restore every original PCM sample with its [residual](codec.py).

| Primary learned render | Sounded human / 6 | Consonants heard / 42 | Exact lines / 6 |
|---|---:|---:|---:|
| Full detail | 6 | 40 | 4 |
| Rank 64 | 2 | 39 | 3 |
| Rank 12 | 0 | 33 | 0 |
| Rank 2 | 0 | 0 | 0 |
| Random joins, full detail | 0 | 39 | 3 |
| Same-line reconstruction | 6 | 42 | 6 |

The full versions sounded like one slightly breathy singer performing evenly spaced drills. Two r sounds came across as d. A few endings were abrupt. Random paths doubled some vowels. Low ranks turned the voice into a pulsing hum. Four lines needed full detail and two retained rank 64. The latter used 91,959 and 94,528 live bytes versus 144,534 and 155,342 PCM bytes. Their exact archives grew to 231,024 and 240,254 bytes. Reversibility costs storage.

Of the 256 supplementary pairs, 228 used identical gestures. All 28 disagreements were at A3. A seeded sample of nine yielded [18 additional shuffled votes](extra-votes.json) before [unmasking](extra-key.json). All sounded plausible. The supplied inventory scored 63/63 consonants and 9/9 lines, the learned inventory 57/63 and 4/9. This enriched subset cannot estimate an overall error rate. No independent human panel, free lyric control, new singer or expressive melody was tested.

## Reproduction and listening guide

Run from the urHASA repository root with an empty output directory and the four pitch directories under the local bank root. The script compares regenerated intermediates byte for byte against frozen JSON at each stage. Listener decisions are replayed from recorded votes. Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 with one BLAS thread were used. Seeds were 81031 for the main study, 81032 for additional requests, 294823 and 6281 for audition order and 81562 for the distribution check. Floating-point differences on other systems can change exact hashes.

```bash
nohup bash benchmarks/urhasa/voice/syllables/reproduce.sh /path/to/milk-ja /tmp/milk-replay > milk.log 2>&1
nohup python -m unittest discover -s tests -p 'test_urhasa_syllables.py' > milk-tests.log 2>&1
```

- Milk-syllables.wav contains six accepted lines in request order. Lines 2 and 5 use rank 64.
- Milk-backtracking.wav compares the first request with random joins, rank 2, rank 12, rank 64 and full detail. Start times in seconds are 0, 4.04, 8.06, 12.09 and 16.11.
- [UR-C01 and UR-C02](../../../../BUGS.md) cover the training index and two invalid final-vowel windows. The corrected search checks the shared interior against full frame codes and rejects incomplete or nonfinite costs. All comparisons were rerun before listening. See [regression tests](../../../../tests/test_urhasa_syllables.py). The earlier [Vela export repair](../recovery/README.md) covers UR-V01.

## Open question

**Goal** — Produce a requested consonant and vowel sequence on a changing pitch contour while retaining the singer's articulation.

**Where I stopped** — Mixed consonants are controllable on one register per exercise. Vowels remain free and full detail carries much of the human sound.

**Clues toward a solution** — Keep the release and neighbouring vowels together. Test uncertainty near the p/t/k split before reducing the sustained region separately. The local order score helped join selection despite a weak identification result.

**Likely unlock** — Use a second authorized bank with independently held-out mixed syllables and a blinded human transcription panel. Replace panel centering once isolated lines match its accuracy on fresh material. Require exact requested vowels, consonants and pitches alongside naturalness.
