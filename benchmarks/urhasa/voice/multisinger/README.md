# What transfers across three MIT voicebanks?

[Audit of missing consonants and shared primitives](sharing/README.md) shows how 214/240 vowel successes survive removal of the first half. The table below measures spectral vowel identity only. See the separate joint listening test for whether the consonants were audible.

1 January 2027 · [Admission and study plan](PLAN.md) · [Original holdouts](validation.json) · [Follow-up](ADAPT.md) · [Known voices](conditioned.json) · [Trained editor](voices.json)

**Keep a profile for each singer.** With all recordings of a voice excluded, the pooled edit moved the spectrum toward the desired vowel in 304 of 360 trials. Only 40 ended closest to that vowel. When training could use other recordings of the same voice, the follow-up editor reached 320/360. In the matched follow-up, a separate model for each singer reached 319/360. These data give little evidence that pooling improves on competent single-voice training.

## What was licensed and used

These repositories release the actual voice libraries or dataset. They were reviewed at the listed commits, including the notices and archive contents. The MIT evidence for the two voicebanks is the release-level licence, sole voicebank purpose and matching internal credits. The ZIP files contain credit lines and no separate conflicting terms. They do not repeat the full licence. These are publisher declarations. They do not independently authenticate every underlying performer, recording history or right. The unit is a bank identity, not a verified distinct human participant.

| Local directory | Pinned data and licence | Inputs |
|---|---|---|
| Matteo | [Matteo V1.7 by Matteo Domolo](https://github.com/pyramidsoftwares/Matteo/tree/40554532e6abacbd4b3d6d181109f0eedd1114a4) · [Pyramid Softwares MIT](https://github.com/pyramidsoftwares/Matteo/blob/40554532e6abacbd4b3d6d181109f0eedd1114a4/LICENSE) | 7 five-vowel WAV rows in MATTEO_1.7.zip, 35 units |
| Yin | [Yin Xinglan Japanese by Zaiyi](https://github.com/ZaiYishe/Zaiyi-s-Virtual-Singer/tree/95b9b38576b515fd096838811089605af6f78980) · [ZaiYishe MIT](https://github.com/ZaiYishe/Zaiyi-s-Virtual-Singer/blob/95b9b38576b515fd096838811089605af6f78980/LICENSE) | 35 one-syllable WAVs from the Japanese Beta 1 archive |
| Martin | [Vocobox human voice dataset](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4) · [Vocobox MIT](https://github.com/vocobox/human-voice-dataset/blob/77248fc69fd93c40a69d49c0cade4144c5d7a9f4/LICENSE) | 20 isolated vowel WAV files at C3. French OU supplies the U slot |

Keep the [three full notices](notices) with the profiles and any copied material. The [loader](data.py) checks all 28 files against [pinned SHA-256 digests](sources.json) before reading samples. It opens the two archives in memory. All 90 selected PCM segments are distinct. [Unit records](units.json) include raw WAV digests and original and resampled coordinates. Exact hashes cannot exclude edited copies or related speakers. Source recordings stay outside this repository.

No prior trained weights, voice codes, speech critics, third-party synthesis models or recordings from Milk entered this experiment. The earlier k-mer counter is reused as code only. [VocalSet](https://github.com/mblackman/vocalset-vowel-voicebanks/blob/main/source/ATTRIBUTION.md) has CC BY recordings under an MIT processing wrapper. [Haruno Nue](https://github.com/Harunouta/NUE-UTAU-TANDOKUON/tree/cd72c190dfc8448cba236de89b5c03a1e85a0404) includes separate terms in nue-utau-単独音/利用規約.txt. Both were excluded. Earlier research using other terms remains separate.

## Unseen banks

The [trainer](train.py) estimates spectral changes for all directed pairs of A, E, I, O and U. Each bank contributes equally after removing each row's mean log envelope. Given the source waveform and two vowel identities, [the editor](model.py) tapers a bounded spectral change into the voiced portion while preserving phase. All source and target recordings of the held bank are excluded from fitting. The target is consulted only for scoring. Earlier Vela experiments and source inspection mean this is an engineering holdout. The repeated pairs share recordings.

The error is RMS dB over a smoothed level-centred spectrum at 48–83% of each active unit. Nearest asks whether the requested vowel's reference is the nearest of all five in that held row, including the source. Moving toward a vowel can leave the output closer to the original.

| Held bank | Unchanged dB | One donor at a time, dB | Pooled dB | Closer than input | Nearest target |
|---|---:|---|---:|---:|---:|
| Matteo | 8.12 | Yin 5.34, Martin 7.34 | 5.65 | 128/140 | 37/140 |
| Yin | 10.99 | Matteo 7.61, Martin 9.43 | 8.31 | 134/140 | 0/140 |
| Martin | 7.91 | Matteo 7.32, Yin 7.87 | 7.44 | 42/80 | 3/80 |

Averaging banks equally, the mean error was 9.00 dB unchanged, 7.49 with a uniformly chosen single donor and 7.13 with pooling. The better donor selected in hindsight averaged 6.76. Only the identity of the 120 matched permutations of the five labels achieved as low a mean predicted error. This is a diagnostic of the latent change with fixed positions, not a test of rendered quality or a population p-value.

**Consonants did not transfer reliably.** In each direction 30 units combine b, g, m, n, p and r with the five vowels. A codebook of eight states is fitted on the training bank. Statistics count overlapping words within each syllable. Overall shape and marginals gave 9/60, adding ordered 2–4-mers 9/60, matched shuffles 10/60, attack features alone 11/60 and combined 9/60. Chance expectation is 10/60. The 720 permutations preserve each consonant row. This test concerns isolated attacks. Connected singing transitions remain untested.

[UrHASA.primitives](../../../../san/hasa/urhasa/primitives.py) found five groups with some O/U mixing for Matteo, two for Yin and five pure groups for Martin. Its two views share a front end and the row structure is supplied. The production editor uses provided vowel names. The unsupervised result cannot justify an assumption of five cleanly learned classes across voices.

## Known banks with complete rows withheld

[The second model](adapt.py) fits a singer mean, a common vowel change and a separate deviation per singer. It omits the same onset across both syllable banks, or one repetition group across the five Martin vowels. No held target controls a correction. The model keeps 25% of the source's deviation, measures its output once and corrects again. Total gain is limited to 24 dB. The leading 14% of the attack is preserved. This also preserves too much initial A on Martin's sustained sounds. This follow-up changes both the training split and the rendering rule, so the matched comparisons below are essential.

| Retained singer deviation | Matteo | Yin | Martin | Total nearest | Mean bank error |
|---|---:|---:|---:|---:|---:|
| 0%, common changes with singer mean | 111/140 | 128/140 | 50/80 | 289/360 | 4.26 dB |
| 80%, preselected mixed editor | 108/140 | 135/140 | 77/80 | 320/360 | 3.18 dB |
| 100%, local only | 107/140 | 135/140 | 77/80 | 319/360 | 3.14 dB |

The local model has slightly lower average error. The one-trial difference in nearest-target count carries little weight. File names approximate phonetic identities across languages. Martin's repeated takes do not constitute independent sessions.

**Listening.** [Votes](votes.json) were saved in 4e477858 before matching the [key](key.json). I identified 9/12 final vowels from a shuffled model audition. Short attacks sometimes sounded clipped or nasal, and the long ones included an audible initial A. There was no independent listener. The replay generates Three-voices.wav from the same edits with the notices embedded. See the [checksum and timings](preview.json). The order is Matteo at 0 s, Yin at 3.01 s, Martin at 6.02 s. Each attempts E, I, O and U from A, with m retained in the first two banks.

## Reproduce and use

Use local copies of the three pinned data trees with the exact directory names in the table. The only required paths are in sources.json. Preserve file bytes including trailing newlines. Run from the repository root with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The codebook uses seed 21403 and the audition uses 21414. Other numerical builds may change exact bytes.

```bash
nohup bash benchmarks/urhasa/voice/multisinger/replay.sh /path/to/banks /tmp/mit-voices > mit-voices.log 2>&1
nohup python -m unittest discover -s tests -p 'test_urhasa_multisinger.py' > mit-tests.log 2>&1
```

The final [voices.json](voices.json) uses all 90 units after evaluation. To edit an already trimmed, active mono syllable represented as floating point samples at 24 kHz, use the following API. The stored editor needs no training archives at inference.

```python
from benchmarks.urhasa.voice.multisinger.adapt import edit
changed = edit(samples, 'Matteo', 'a', 'i', detail=.8)
```

## Remaining question

**Goal** — Learn a shared description that improves on each singer's own labelled examples in connected singing.

**Where I stopped** — Isolated vowel substitutions are usable as a prototype. Onsets did not generalize and there are no matched connected transitions here.

**Clues toward a solution** — Separate voice colour and attack timing. The listener heard the original vowel even when the measured steady state matched. Compare attack-aware edits against the same whole-row splits.

**Likely unlock** — Obtain MIT releases containing continuous syllable chains from several performers with repeat sessions. Hold out entire sessions and singers and score onset identity and human judgments before promoting a shared model.
