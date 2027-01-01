# What survives in a continuous sung phrase?

1 January 2027 · SAN urHASA · [Three-page brief](Connected_voice.pdf) · [Plan](PLAN.md) · [Recording credits and terms](SOURCES.md) · [F29](https://github.com/jutaipal/reasoning_helper/commit/dd63e48c7b8fd2239d2a420a23dbfd3c30008790)

**Finding.** On three held-out voicebanks, the discovery procedure named 31 of 80 recurring consonants correctly. In a separate listening test, additional checks reduced noticeable distortion while first-choice identity accuracy stayed at 23/24. Keeping an existing sound and identifying it are different tasks. There was no attempt to insert a consonant, compose an utterance from pieces or synthesise a new lyric.

## Evidence and timeline

- Plan and 80 input blob IDs at bb20dcd9. Japanese pitched, consecutive vocal exercises, approximately 615 s. They are useful examples of continuous articulation under a very narrow protocol. They do not supply free lyrics, varied melody or expressive phrasing. Distinct voicebanks serve as the singer split. Shared exercise scripts and any unverified common performer remain limitations.
- Boundary correction VC-01 and held predictions at f579347f. The detector now excludes an incomplete 34-frame neighbourhood before the seven-frame look-ahead. Doro-nu has no qualifying change and remains in the denominator.
- Nine reductions per take and blinded order at 2dd1109d. [First-choice transcriptions](votes.json) locked at 5e6b777b before matching to the key. Follow-up assignments at f4c92f3a and [second transcriptions](second.json) at d38e5d64. The order was hidden from the model listener by procedure, not by a separate custodian.
- Final [grading](grading.json), tests and replay at 2377d649. Standard H-ASA components are imported from san.hasa. No changes to shared API or default acceptance rules. Model and feature choices are experimental. This is a pilot, with no claim of calibration or human agreement.

## Discovery from intact trajectories

One full recording carries one target, the recurring consonant row. Read the eight target symbols b g k m n p r s as broad row names including allophones. No boundary labels, adjacent syllable splicing, padded attacks or donor samples. A voiced region is used for measurements. The codec processes the full waveform including breath and room noise. The original 44.1 kHz mono PCM hashes are unique. Source-level partitions are fixed by bank. Each fold learns from the other two, excluding the held bank from cluster discovery, naming, comparator fitting and basis estimation.

The observation frame is hand-designed. It includes global spectral moments, temporally ordered changes on both sides of recurrent rises in voicing, differences between adjacent time bins and local extremes. The two weightings fed to UrHASA.primitives share data. Their agreement is a sensitivity check. Recursive matching determines the leaf count without the number of target consonants. Training labels ground anonymous leaves after learning, with a unique plurality required. A failed assignment or tie abstains. The comparison uses labelled nearest centroids with the same dynamics, or global moments alone. See [implementation](learn.py) and [complete trace](recognition.json).

| Held bank | Takes | Leaves | Learned correct | Abstentions | Labelled | Global | Exact null tail for learned |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALYS | 16 | 8 | 5 | 11 | 8 | 4 | 120/40320 |
| Dorodoro | 32 | 15 | 9 | 11 | 10 | 12 | 480/40320 |
| Hitsuboku Kumi | 32 | 16 | 17 | 1 | 17 | 10 | 48/40320 |
| All | 80 | | 31 | 23 | 35 | 26 | |

Exact within-bank permutation of the eight names as blocks, keeping every vowel context of a name together, including ties. This tests exchangeability of the name assignment given a fold. The folds reuse training material. Do not pool p-values or infer performance for a population of singers. All out-of-bank predictions, permutations by score, abstentions, training indices and feature scales are archived. The learned recalls out of ten are b 0, g 4, k 2, m 5, n 0, p 4, r 6, s 10. Seven b and four n predictions abstained. All three named b errors became p. No per-syllable correctness or probability calibration was measured.

### Order control and F29

Keep counts fixed, alter the relationship, and ask which observer notices. On a second representation fitted to the training banks, shuffle the sequence of acoustic symbol indices within a take. This never changes the sound files. F45 detected a difference on 0/80 unigram histograms and 80/80 lag-four pair histograms. The labelled sequence reader got 31/80 intact versus 26/80 after the shuffle and 27/80 from the unigram comparator. The anonymous sequence hierarchy scored 6/80 intact versus 7/80 shuffled. This negative result matters. Sensitivity to order alone does not establish sensitivity to identity. Shuffling is a destructive challenge, not a model of natural singing or an exchangeable null. [Full order and k-mer experiment](orders.json).

F29 applies before evaluation. Even the strings 0010 and 0100 agree on length, endpoints, singletons and all adjacent pair counts, yet only the former contains 001. A learner limited to those measurements cannot decide that target in both worlds. In this application the missing information could include anticipatory voicing, release or timing. The pilot does not isolate which one. F45 separately asks whether an available difference survives measurement and readout.

## Reversible reduction and first-failure backtracking

Resample each uncut take to 16 kHz and scale its peak to 27000. Fit a shared PCA basis on overlapping 240-sample windows with 120-sample stride using unit trace per training take. Quantise projections at ranks 220, 168, 120, 80, 48, 24, 12, 6 and 3. Each level is directly decoded without its residual. All 720 stored-in-memory residuals restored the exact normalised 16 kHz bytes. Upstream 44.1 kHz recordings stay unchanged. The research record stores hashes and measurements, not waveform packets.

The global criterion is relative waveform error at most 0.22. Additional F45 probes bound the maximum local waveform and first-difference relative errors at 0.52 and 0.58 over 30 ms windows spaced 10 ms apart, with a final end-aligned window and 1% RMS noise floor. They also require a stable assigned leaf and stable label-assisted prediction. The decision sees no held truth. H-ASA stops at the first failed check or missing evidence. These pre-listening thresholds serve as heuristic tolerances. A missing leaf cannot pass. An assigned leaf without a unique name can still demonstrate preservation of its acoustic grouping. Such cases have **no identity certificate**.

| Rule | Kept reductions | Original fallbacks | Live bytes including fallbacks | With exact corrections |
|---|---:|---:|---:|---:|
| Original | 0 | 80 | 19,677,208 | 19,677,208 |
| Global error | 80 | 0 | 4,816,492 | 23,625,617 |
| Global + F45 | 53 | 27 | 16,604,534 | 25,948,869 |

Basis costs another 211,200 bytes per fitted fold. Neither archive saves space. F45 retained more detail on every take. All 80 global-only selections violated or lacked at least one additional check. In the 53 retained F45 reductions, only 19 learned names were correct and 16 were unresolved. F45 preserved errors too. The comparison does not separate extra bandwidth from better allocation. See [steps](steps.json), [codec](continuous.py) and [selection](experiment.py).

## Listening and rollback

One Codex listener knew the inventory and heard a few disjoint source format checks. One complete take for each bank and consonant was chosen from the a row for ALYS and Kumi and the o row for Dorodoro. The primary test mixed all three conditions. The 72 presentations represent 24 distinct takes. Some states are identical. A tilde flags audible degradation, not a wrong consonant. The listener had no independent panel. The remaining 56 takes are machine-audited only.

| Condition | Correct | Flagged quality | Correct and unflagged | Original fallbacks |
|---|---:|---:|---:|---:|
| Source reference | 23/24 | 2 | 21/24 | n/a |
| Whole only | 23/24 | 20 | 4/24 | 0 |
| F45 | 23/24 | 1 | 22/24 | 9 |
| Rank 3 follow-up | 0/24 | 24 | 0/24 | 0 |

I heard the hisses and brief releases in the clearer versions. In ALYS-na I heard m at rank 24, n at rank 120 and n in the reference. The learned name abstained at both ranks. All 15 reduced F45 takes were transcribed correctly, one with a buzzy tap. At rank 3 I heard mostly pitched pulses, rating 21 attacks absent and three uncertain. Even the whole error rule rejected that extreme. There is no evidence here that F45 improves aggregate consonant identification.

A secondary, **target-assisted** review replayed the heard candidates through H-ASA, with the additional requirement that all votes on the selected PCM agree with the target and be free of quality flags. Two richer versions of Kumi-ra sounded clear. Rank 168 passed and 120 failed perception. Identical Kumi-ba and Kumi-pa references received conflicting b/p votes despite correct retests. Identical ALYS-ma and ALYS-sa originals received inconsistent quality flags. Keep all four unresolved. Final disposition is 15 reviewed reductions, five originals only and four unresolved. The extra 32 presentations are a diagnostic follow-up, never an independent test set. No assessment of creating missing consonants from scratch follows from preserving a recorded source.

## Reproduction

Use the [source manifest](recordings.json) and [reuse terms](SOURCES.md). Place the pinned files under their local names in one directory. The loader requires exact blob IDs. No bank audio is redistributed. From the repository root with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, run the following with a fresh output directory.

```sh
b=benchmarks/urhasa/voice/multisinger/identity
nohup bash "$b/replay.sh" /path/to/recordings /path/to/new-output > voice-replay.log 2>&1
nohup python -B -m unittest discover -s tests > voice-tests.log 2>&1
nohup python "$b/brief.py" > voice-report.log 2>&1
```

The brief uses ReportLab. Seed 290451, primary and secondary listening order offsets 19 and 111. A fresh replay matched all six JSON outputs byte for byte here, including the audition hashes. Other BLAS versions can change exact floating-point serialisation. The script repeats the computation and scores the frozen transcriptions. It cannot reproduce a subjective judgement. All 77 tests passed, including both-edge regressions, leakage checks and the conflicting-repeat rule.

## Open problem

**Goal.** Produce an unseen lyric in a held-out voice with intelligible connected articulation. **Where this stops.** These source sessions repeat one consonant on a constrained pitch. They lack diverse word-to-word and note-to-note relationships. Anonymous naming missed two classes completely. **Clues.** The largest gap is between hearing and naming. Global summaries can lose a nasal distinction, and even perfectly retained leaves can have incorrect names. **Likely next step.** Collect permitted continuous phrases spanning changing consonants, pitches and words, withhold performer and text together, test a contextual decoder against source and bandwidth-matched controls, and obtain independent full-phrase transcriptions. The current result gives no basis to assemble isolated sounds.
