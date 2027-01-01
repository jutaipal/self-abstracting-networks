# Vela · start with a human sung vowel

1 January 2027 · branch `singer-reversible-primitives` · pilot after `4a32fd41`

**Listen first.** One packet can reproduce two demonstrations. The source
is Martin's isolated sung A from the [Vocobox human voice dataset](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4),
copyright 2014 vocobox, [MIT notice](VOCObox-LICENSE.txt). This pilot uses
isolated vocal sounds only. No melody, lyrics, accompaniment or voice
cloning model is involved. Vela is the project name.

| File | What to listen for |
|---|---|
| Vela-ladder.wav | Original take, 24, 8, 3, 1 components, stationary pulse, then return to 8 |
| Vela-edits.wav | At 0 s, the same A unchanged in pitch, down 3 and up 4 semitones. At 5.06 s, A, E, I, O, U. At about 13 s, LA RA MA WA SI SHO KU |

The samples are peak matched with short edge fades. Exact start times and
render hashes are in [listening.json](results/listening.json). I listened
to the first A take, two checks and both final demos. I heard some softening
at eight. At three the low A lost enough detail to sound like an instrument.
The stationary version sounds like a buzzer. Restoring eight brought back
much of the human texture. Pitch changes retained a recognizable voice.
The syllables have more convincing nuclei than before, with a stiff transition
into the same sustained vowel. L can sound like Y, T like CH. This is an
auditory judgment by a model, not a finding about human listeners.
[First listening record](LISTENING.md) · [Pilot plan](PLAN.md).

## Where this belongs

Put perceptually gated removal and restoration of detail in **H-ASA** as
a domain adapter. Here the representation family and actions are fixed.
The singer supplies the coordinates, the acoustic code proposes smaller
models and listening decides where to backtrack. The current code is a
standalone research implementation, with no change to Vela's existing
default, H-ASA's orchestrator or the urHASA branch.

Use **urH-ASA** for a future experiment in learning a translation between,
for example, a cycle description and a phoneme or source–filter description.
Require a held-out intervention to keep its meaning in both languages.
Changing pitch should preserve the target vowel and changing the vowel
should preserve pitch. Check which compositions remain identifiable when
either representation is incomplete. The current pilot supplies the
operations and vowel names, so it does not demonstrate learned grounding
or discovery of a representation language.

## What the experiment did

* Track pitch cycles by local waveform correlation. Learn an ordered singular
  vector basis on each token's aligned waveform windows. Quantize the basis
  and gains. Overlap-add with the measured clock. The final collapse replaces
  that clock and the gain trajectory by constants. This is a lossy codec
  with an optional exact correction. It is restricted to sustained, mono
  44.1 kHz PCM16 vowels near C3. Rolling back to a higher rank requires
  the archived packet at that rank or the restored original.
* Across 20 tokens the eight-component packets used 404,175 bytes for
  2,135,088 PCM bytes (18.93%, including basis and timing). The correction
  files used another 1,824,321 bytes. Full restoration costs 104.4% of
  original size before the edit palette and software. Exact rollback is not
  lossless compression. All 100 sidecar checks restored every PCM sample.
  The lossy editing path never sees a sidecar or donor audio from the
  held-out targets. [Per-take measurements](results/ladder.tsv).
* Pitch uses a scaled cycle clock and nearest-grain overlap-add. The
  40 pitch shifts had median absolute error 0.61 cents, maximum 3.33.
  Duration was preserved exactly. Playback-rate resampling had median
  error 1.37 cents and changed duration by approximately +19% or −21%.
  These are centre-window F0 checks, not proof of artifact-free edits.
  [Pitch data](results/pitch.tsv).
* For each of the five vowels, three takes supply median spectral profiles,
  with the fourth held out as an editable source and an evaluation target.
  All share one singer and recording series. Earlier pilots used the corpus.
  Transfer log spectral differences between vowels, retaining source phase
  and its measured timing. Two additional feedback passes correct remaining
  envelope error. Use the French ou token for U. The E token sounds
  rounded, so it is a poor match for the English EH recognition label.
* On the 60 actual vowel changes (20 pairs at three pitch settings),
  an independent feature extraction followed by nearest held-out template
  selected the intended vowel 35/60 times. Unchanged input gives 0/60
  because identity targets are excluded. Mean shuffled count was 12/60.
  Exact shared label permutation p = 8/120. All A targets were classified
  as O and all O targets as U. Pitch stayed within a median of 0.99 cents
  of the intended change. The English [PocketSphinx critic](../VELA.md)
  recognized 13/60, but also only 1/5 original vowels. It is a weak
  judge on these sustained sounds. [Vowel data](results/vowels.tsv).
* No consonants were recorded in this bank. L/R/M/W use time-varying
  spectral shapes from the Flite rms speech voice applied to the human
  pulse train. S/SH/F/P/T/K use seed 71023 noise shaped by speech onset
  spectra. The provisional direct noise splice sounded detached. The final
  renderer uses a 34 ms overlap for unvoiced bursts and a slower transition
  for voiced consonants. Timing windows are supplied for these speech
  prompts. No Flite waveform was concatenated into the final demonstrations.
  The four-way onset test with vowel given scored 24/60 versus 15/60 with
  no onset. The hits were L 8, R 3, M 10 and W 3 out of 15 each. Five
  of 24 global label permutations tied or exceeded 24. [Trials](results/onsets.tsv).
* In an additional listening check I knew the inventory and balancing,
  but the sequence was shuffled. I committed the key digest at `149e326a`
  and my [guesses](results/judgment.json) at `bf7e9160` before reading
  [the key](results/key.json). I matched all 16 constrained choices.
  My first impressions included both Y for L and CH for T, corrected in
  the forced choices using the known alternatives. This is not free
  transcription or independent listener validation. The items include
  repeated consonants and borrowed speech shapes. Do not compare 16/16
  directly to the recognizer trials. The inputs and choices differ.

## Replay

Run from the repository root. Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and
FFmpeg 7.1.6 with Flite rms were used. The demos need no network access or
external dataset. They were replayed with identical WAV hashes. The
restoration check binds to the decoded PCM bytes. On another platform
any differing rounding will produce a loud error rather than a silent mismatch.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
m=signed_recursive_autoseed.reversible_voice
nohup python3 -m "$m.human.demo" --out preview > listen.log 2>&1
nohup python3 -m unittest -v "$m.human.test_cycles" "$m.test_voice" "$m.test_vela" > tests.log 2>&1
```

For a single edit without the restoration residual, use the following
API. The demo source is the fourth sorted A take, `_-a-c3-5.wav`.

```python
from pathlib import Path
import numpy as np
from signed_recursive_autoseed.reversible_voice.human.cycles import Packet
from signed_recursive_autoseed.reversible_voice.human.edit import HERE, edit
packet = Packet.load((HERE/'results/voice.npz').read_bytes())
with np.load(HERE/'results/palette.npz', allow_pickle=False) as palette:
    y = edit(packet, palette, source='a', target='i', steps=4)
```

For full recomputation use the [previous setup](../VELA.md) with only
the Vocobox checkout at `box/` and the pinned English acoustic model at
`acoustic/`. The root must be writable for regenerated Flite controls.
The one-pass blind sequence can be regenerated with its revealed seed.

```bash
nohup python3 -m "$m.human.pilot" --data . --out replay-human > human.log 2>&1
nohup python3 -m "$m.human.blind" --data . --work order --seed 67128173426445 > keyhash.log 2>&1
```

## What remains open

**Goal.** Natural changing syllables in a connected vocal line.
**Where I stopped.** Only isolated low vowels with edited attacks were
tested. A human listening threshold and sung consonant transitions are missing.
**Clues.** Most naturalness loss occurred when the waveform basis became
very small. Vowels survived some pitch changes, while consonant judgments
depended on context and the set of allowed responses.
**Likely unlock.** Hold out several singers and entire recording sessions.
Record actual syllables at multiple pitches plus connected transitions.
Compare source, rank choices and regenerated syllables with hidden labels
and free human transcription before choosing a general stopping rule.
