# Can the model sing a line it has never heard?

1 January 2027 · urHASA · [Research brief](New_singing.pdf) · [Design](PLAN.md) · [Independent evaluation](EXTERNAL.md) · [Source credits](../identity/SOURCES.md)

**Partial result.** The synthesiser sang five new, short Japanese lines from text symbols and original scores. It predicted every frame in a single trajectory and rendered that trajectory in one WORLD call. Hearing the correct words was possible. None of the versions sounded convincingly human to the model listener. With one training voicebank held out, just one of fifteen primary lines passed all the H-ASA checks. An exploratory second search added one. No unrecorded lyric has a human reference here.

## Frozen evidence

| Stage | Record | Commit |
|---|---|---|
| Before fitting | [Three original scores](scores.json), [additional sources](inputs.json) | fa990cb7 |
| Development and two further lines | [All-bank development](development.json), [two fresh scores](fresh.json), [external plan](EXTERNAL.md) | 9c57937e |
| All-bank runs | [Predictions](generation.json), [external outcomes](external.json), [shuffled key](audition.json) | 104d70ed |
| First listening | [25 votes](votes.json) | d35ced60 |
| Aggregate results and exploratory movement | [Summary](summary.json), [motion](motion.json), [variants](colour.json) | ec1df3ba |
| Implementation and corrections | [Tests](../../../../../tests/test_urhasa_phrases.py), [VC-02](../../../../../BUGS.md), [20 further votes](colour_votes.json) | 8e856b30 |
| Repeated holdouts | [Key](held_key.json), [15 votes](held_votes.json), [full results](holdouts.json), [summary](held_summary.json) | 020b37f8, 47d14b32, 6a440ab7 |

## Where learning enters

The inputs are 80 uncut human Japanese pitched exercises from ALYS, Dorodoro and Hitsuboku Kumi by Cubialpha plus four continuous scale runs by VocalSet f2. [VocalSet](https://doi.org/10.5281/zenodo.1203819) by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The recordings are analysed and resampled, including pitch and timing measurements. All three Japanese sources appeared in earlier studies. Scale recordings supply pitch statistics and changes in technique but no lyrics. The connected exercises supply vowel and consonant context but have a recurring consonant and little pitch change. No training performance demonstrates both changing lyrics and melody together. Generalisation across these contexts is a hypothesis under F29. The data cannot establish an unrestricted model of singing.

Each exercise supplies a continuous feature matrix and its complete phonetic sequence. There are 624 score positions including standalone nasals. The oto timing metadata anchors 527 positions and 97 are interpolated on the exercise grid. The model sees these times during supervised fitting. It never extracts or rejoins syllable audio. The score-to-trajectory mapping has shared coefficients for a continuous vowel field, overlapping time functions around changes, previous vowel, articulation, phrase-initial position and interactions. Ridge penalty 3.0. The outputs are 72 log spectrum cepstral coefficients, 12 noise coefficients, voicing, pitch deviation and level every 5 ms. A single trajectory of pulses and noise is rendered at 16 kHz with [WORLD](https://github.com/mmorise/World/tree/c794856b537758a3d300757db2e5e31685a822c2). No output has a held reference as a fallback. No prerecorded consonants, pretrained voice clone or concatenative synthesizer.

The first acoustic grouping, which included larger excursions in absolute level, found one leaf. A second observation emphasised relative voicing, level and spectral movement and clipped extreme observations. UrHASA.primitives matched two correlated views recursively. The search allows up to six branches per node after the higher-arity proposal hit the existing factorial budget. Four pooled groups emerged. Acoustic grouping receives no names. The training transcripts map each consonant to a distribution over those groups. The group-only decoder uses that distribution plus vowels. The full decoder adds the actual training consonant labels, and the context version includes local interactions. These are **transcript-assisted** results. Groups alone confounded m, n and r. Hand-designed observations, timing anchors, a temporal basis and a pitch controller remain assumptions.

The pitch controller estimates glide speed, residual variation and vibrato rate from four real scale runs. Score, durations and articulation targets are supplied. The line is new, whereas the pitch rule is partly specified by hand. This is an experiment in performing an original score. There is no claim of learning composition from the exercises.

## H-ASA and F45

The progression is context at 72 coefficients, labelled plus groups at 60, groups at 42 and vowel-only at 24. All steps generate anew. Each packet retains a float32 live matrix and a compressed correction, and restores its original predicted float64 matrix exactly. This tests reversibility, with no storage benefit claimed. The correction is excluded from listening and decoding. The original matrix is itself machine-generated. An empty selection is an abstention. We still listen to the rejected context version for diagnosis.

Score each voice with a separate filter-bank nearest-centre reader, using acoustic onset and vowel windows. A different readout estimates pitch again from the waveform. A note hit requires absolute median pitch-centre error at most 50 cents and at least 65% voiced interior coverage. See the [pitch and syllable reader](judge.py). F45 also requires mean absolute note-centre error at most 35 cents, every requested onset and vowel, and limits on local and consecutive changes. The local bound is 0.47 times the reference transition norm plus 0.1. The difference between adjacent transitions uses 0.64 times its reference norm plus 0.7. These heuristic thresholds stayed fixed. The reference for the two relative tests is the unreduced generated prediction. A faulty prediction can therefore survive both tests. Reader validity and naturalness require separate checks.

| Pooled candidate | Target notes / 29 | Reader onsets / 29 | Reader vowels / 29 | Both / 29 |
|---|---:|---:|---:|---:|
| Vowel-only | 28 | 3 | 22 | 3 |
| Acoustic groups and vowels | 28 | 13 | 25 | 10 |
| Labels without groups | 28 | 27 | 26 | 24 |
| Labels and groups | 28 | 27 | 26 | 24 |
| Context interactions | 28 | 29 | 25 | 25 |
| Flat steps without expressive variation | 29 | 27 | 20 | 19 |

The pitch-only rule accepted four vowel-only states. F45 accepted none of them. Three pooled lines passed. The other two, Beside you and Sand, failed even at the richest primary level. The extra note variation sometimes hurt pitch tracking. Labels alone nearly tied the full system. The apparent one-syllable gain includes context and a different spectral budget.

| New line | Reading | Pooled selection | Listening |
|---|---|---|---|
| なみがかさなる | Waves overlap | Full | Clear k and a buzzy sustain |
| きみのそばに | By your side | Abstain | K sounded close to t, two i vowels classified as e |
| さくらがさく | Cherry blossoms open | Context | Audible hiss and tap, rigid ending |
| そらがすむ | The sky clears | Context | Distinct consonants, hard note changes |
| すなのなか | In the sand | Abstain | Recognisable, automated pitch and vowel failures |

## Generalisation and false assurance

Only score information and training voices enter the generator in each rotation. Excluded voicebanks supply real exercise targets for acoustic prediction and supply a separate recognition model. That reader is calibrated on its own bank by leaving each recording out. Repeated consonants, pitch conventions and recording setup create dependence. We do not infer independent performers beyond distinct sources. The listeners cannot compare against a recording of the novel text by the excluded singer. This is a test of transfer, not a demonstration of reproducing an unseen singer's timbre.

| Excluded bank | Real takes | Learned leaves | Reader on real CVs | Reader on generated CVs | Note hits | Primary gate |
|---|---:|---:|---:|---:|---:|---:|
| ALYS | 16 | 4 | 62/96 | 12/29 | 28/29 | 1/5 |
| Dorodoro | 32 | 5 | 101/224 | 10/29 | 28/29 | 0/5 |
| Hitsuboku Kumi | 32 | 4 | 105/224 | 6/29 | 28/29 | 0/5 |

One of 15 main holdout versions passed. The other 14 heard versions are diagnostic. Held readers recognised 28/87 syllables. Their low accuracy even on real singing (268/544) limits this finding. The five shared melodies and three correlated fits do not constitute 87 independent trials. Separate full-phrase judgements are archived. The single Codex listener knew the expected texts and heard the clear versions repeatedly. In the shuffled primary comparison, I could identify every line in the review, label-only and flat versions. None of the group-only or vowel-only versions yielded a fully correct line. Audible syllables alone did not make the output sound human.

Two more banks were excluded entirely from synthesis. The external readers derived from **曦和律** by Kohane君 and **Milk by Xepheris** identified 11/29 and 12/29 syllables on the reviewed outputs, respectively. Milk lacked four requested b/g onsets, counted as misses. Their real-recording checks scored 57/112 and 58/79. Standalone nasal and incomplete analysis windows are excluded by design. Training-bank models predicted local spectral changes in intact held exercises at known times. The context version beat a cyclic wrong-consonant control by 6.29 and 9.76 dB in local RMS log spectrum error. Exact paired sign tests by consonant row gave 1/256 and 1/64 under sign symmetry, without adjustment for multiple exploratory comparisons. Against labels alone, the context gains were −0.01 and +0.35 dB with respective tails 140/256 and 9/64. The simplest labelled model remains competitive. Dorodoro was a negative result in the original rotation, with local error 20.08 dB versus 17.06 dB for vowels alone. No causal advantage of urH-ASA is established.

## Attempts to improve naturalness

A follow-up estimated covariance of pitch, level and spectral changes from full scales. Three strengths of continuous random variation were explored. I then heard 20 shuffled versions using a pooled or partly individual training-bank envelope. Some endings and glides were smoother. All 20 still sounded synthetic and all missed at least one F45 check. These exploratory variants received the same probes but were not part of the primary backtracking ladder.

A final [targeted search](refine.json) kept the checks fixed and tried up to four settings of articulation contrast and interior pitch stabilisation on each failed line. The two pooled failures remained. One additional held-out performance passed, the line Sky in the Dorodoro holdout using 36 coefficients. I heard “so ra ga su mu” with a conspicuously mechanical tone. The held reader heard “sa ra ge se mu”, 5/5 onsets and 2/5 vowels. This changes the exploratory machine result to 2/15. The original 1/15 result is the primary comparison. No claim of natural singing follows.

**Goal.** Learn how a singer sets an unseen sentence to music. **Where this stops.** Timing and modulation within held vowels, release, breath and articulation vary together in human singing. Our observation sets separate them. **Clues.** Pitch following is strong even when every consonant vanishes. The old observation problem recurs if generation blends overlapping articulations into the same average. **Next discriminating test.** Collect fully authorised intact sung sentences crossing words, pitch and performer. Withhold singer and words together and compare naturalness with recordings and bandwidth-matched resynthesis in a blinded human test. Do not infer human naturalness from F45.

## Replay

Use authorised local copies, in the exact revisions pinned in [inputs](inputs.json), [identities](../identity/recordings.json), [Xi](xi.json) and [Milk](../../syllables/manifest.json). Keep mirrors under owner/repository and preserve their original paths, byte encodings and line endings. No raw audio, fitted voicebank or audio fragments in git. See the individual [terms](EXTERNAL.md). From the repository root, using Python 3.12, SciPy 1.17.0, NumPy 2.3.5, g++ and the pinned WORLD sources, run the following. Choose empty output paths.

```sh
b=benchmarks/urhasa/voice/multisinger/phrases
export WORLD_SRC=/path/to/World/src
nohup python "$b/stage.py" /path/to/mirrors /tmp/voice-inputs
nohup bash "$b/replay.sh" /tmp/voice-inputs/base /tmp/voice-inputs/extra /path/to/milk-ja /tmp/voice-check > voice.log 2>&1
nohup python -B -m unittest discover -s tests -p 'test_urhasa*.py'
nohup python "$b/brief.py"
```

The staging check verified 103 local links. All 80 consecutive trajectories ran through the corrected auxiliary grid and full cepstral analysis. The 95 tests run here include the urHASA tests and the focused F45 and perception tests. A fresh rerun from the stored feature arrays reproduced generation, external, audition and summary records exactly. The three fold predictions and shuffled identities also matched a separate generator-only run. The full single-command script is supplied for replay, with exact comparisons that can be sensitive to compiler, BLAS or FFT versions. The verification here ran the stages separately. An ancillary WAV metadata warning from SciPy does not affect the pinned audio. ReportLab is optional for the brief. The listening votes are frozen inputs, not reproducible human observations.

The three pooled passes are take-0-full.wav, take-2-context.wav and take-3-context.wav in the replay directory. The listening copies have exactly those PCM hashes and additional credit metadata. Seeds 50011 plus line index for main synthesis, 672412 for order, 51907 plus line index for correlated variation, 734452 for its order, 57013 for holdout order and 8402 for the final search order. No shared H-ASA or urH-ASA defaults changed.
