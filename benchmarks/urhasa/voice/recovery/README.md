# Vela learns a vowel inventory from the recordings

1 January 2027 · urHASA · [First protocol](PLAN.md) · [Motion follow-up](MOTION.md) · [Original 40 edits](../README.md)

**The 21 failures were disagreements with acoustic templates.** On a shuffled playback I could identify the intended vowel in all 21 old edits. Only 12 of those 21 sounded plausibly human. Changing the spectral envelope resolved the measurement disagreements far more consistently than it improved perceived naturalness.

## What the model derived

[UrHASA.primitives](../../../../san/hasa/urhasa/primitives.py) takes two aligned numeric arrays. The [adapter](learn.py) removes recording names and shuffles rows before fitting. One view samples a smooth log spectrum over fixed frequencies. The other samples 32 harmonics of the measured pitch and subtracts their mean. Both come from the same audio. For each possible cut of two Ward trees the learner requires at least two observations per group and a common partition. It invokes the action matcher on membership indicators, admitting only a permutation with zero discrepancies. It takes the cut that maximizes the smaller of the two silhouettes above 0.25, using one group if none passes.

```python
from san.hasa.urhasa import UrHASA
model = UrHASA.primitives(envelopes, harmonics)
primitive = model.assign(new_envelope, new_harmonics)  # None if views disagree
```

Only after the partition freezes are training labels used to name pure groups. The synthesis dictionary is the full mean log spectrum for each group. Source phase, duration and the pitch clock remain local to the source. The input views, recurrence rule, distance, candidate families and intervention semantics are supplied. Count, membership and prototype values are learned. This is a small-data demonstration of acoustic grouping in one voice. It cannot establish universal phonemes.

| Fitting inventory | Training takes | Groups found | Worst-view silhouette | Named correctly on other takes |
|---|---:|---:|---:|---:|
| Original | 10 | 5 | 0.595 | 10/10 |
| Add French U, retaining OU | 12 | 6 | 0.635 | 12/12 |

The two tests overlap. Supplying two takes per class makes the true count equal to the maximum possible. [Repeating with three](support.json) admits up to seven or nine groups and still finds five or six with exact membership. This check never supplies editing data. The original pilot used a single male singer near C3, with related acoustic views, balanced sampling and previous exploratory inspection of this corpus.

The order permutation preserved both partitions. Of 99 whole-take cross-view shuffles on the original panel, 96 supported no split and three supported only two groups. The expanded panel produced no split in all 99. Independent Gaussian noise gave no split in either panel over 99 draws each. Shuffling names after fitting kept every group pure in 2/999 and 0/999 draws respectively. See the [fitted coordinates, membership, assignments and raw controls](discovery.json). On these takes, supplying the labels to the same averaging procedure would yield exactly the same groups. Gains in rendering cannot be attributed to unsupervised learning alone.

## What changed in the failed edits

We regenerated [all 40 previous cases](renders.json), checking original pitch measurements, duration, both spectral predictions and prior decisions against the previous commit. All 19 previously passing waveforms were left untouched. The 21 failures comprised 8 A, 8 O and 5 I targets. A lossless correction restored every source before retrying. The same two spectral observers, 10-cent pitch bound and exact duration constraint applied throughout.

The prior editor estimated a contrast between two templates before adjusting its output. [The retry](render.py) estimates the discrepancy between the actual pitch-shifted waveform and its intended learned spectrum. Three bounded frequency-domain gain updates preserve phase and local variation. The fit never uses a target waveform from the test takes. The first observer shares the two development takes used for fitting. The other uses a separate third take. Both are template measures.

| Candidate for the 21 | Acoustic passes | Plausibly human and correct vowel |
|---|---:|---:|
| Prior edit | 0 | 12 |
| Prior editor, more detail alone | 2 | Unrated |
| Learned envelope, rank 24 | 21 | 14 |
| Learned envelope, rank 8 | 21 | 13 |

On two new pitch settings (−2 and +2 semitones), using the same fourth takes but no per-case selection, [rank 8 passed 40/40 versus 20/40](transfer.json). Median absolute pitch error was 0.86 versus 0.91 cents. Worst error **increased** from 7.91 to 8.73 cents. No listening-based selection was done on these 40 additional edits.

As an additional diagnostic, the [English PocketSphinx speech recognizer](external.json) identified one of five unmodified test vowels correctly. On the 21 previous failures it scored 1/21 for old, 2/21 for rank 24 and 1/21 for rank 8. That does not corroborate the template gains. The poor result on raw French sung vowels makes it a weak independent observer.

## Listening and H-ASA decisions

I listened to the earlier syllable demo. I heard consonant sounds, including S, SH and K, and some softened onsets that sounded closer to Y or W. The previous code creates those attacks using speech references. The singing material here is isolated sustained vowels. It provides no evidence about connected lyrics.

The first shuffle contained 73 clips, including all old failures and both candidate depths. [The model listener's impressions](votes.json) were committed before [revealing the order](decisions.json). H means plausibly human, B borderline or audibly processed and S clearly synthetic. I rated 4/5 raw takes H and 5/5 flattened controls S. I heard the expected vowel on all 63 edited clips. Relative to the old failed edits, four became H and two lost H at rank 24. At rank 8 four became H and three lost H. These small paired differences do not establish a reliable improvement in human perception.

[H-ASA](decide.py) rechecks exact restoration, packet size reduction, duration, pitch, both vowel classifications and the recorded listening veto. It evaluates rank 24 and then rank 8, stopping at the first failure. It retained 13 rank-8 packets and one rank-24 packet. Seven went back to the original source. Only the source packet costs enter that ladder. Editing dictionaries and the storage needed for exact correction preclude a total compression claim.

For these seven only, [a second branch](motion.py) retained 24 time samples per learned envelope and changed the phase response. This was a follow-up prompted by the initial failures. The [second shuffled pass](motion-votes.json) included five other raw takes and the seven repeated rank-24 rejects. All five raw takes passed. One repeated reject changed to H, illustrating listener variability. The new version passed listening on three and passed both acoustic checks on seven. These repeated judgments are from one model with knowledge of the task, not independent human ratings. Identity was hidden during rating, although pitch, timbre and repetition give clues.

## Reproduce from urHASA

The [singer code](https://github.com/jutaipal/self-abstracting-networks/tree/9ffc540dda6218e63f6bd28ceeaf0567703a47e0) must be on PYTHONPATH. Use [Vocobox](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4) in `$DATA/box`. Copyright 2014 vocobox, [MIT license](https://github.com/jutaipal/self-abstracting-networks/blob/9ffc540dda6218e63f6bd28ceeaf0567703a47e0/signed_recursive_autoseed/reversible_voice/human/VOCObox-LICENSE.txt). Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. The adapter checks input hashes. Use matching numerical libraries for exact waveform hashes. These commands replay fixed votes. New listening requires separately recorded ratings before reading the key.

```sh
export PYTHONPATH="$PWD:$SINGER"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.urhasa.voice.recovery
b=benchmarks/urhasa/voice/recovery
mkdir -p work
nohup python -m "$m.learn" "$DATA" > work/discovery.json 2>work/learn.log
nohup python -m "$m.support" "$DATA" > work/support.json 2>work/support.log
nohup python -m "$m.render" "$DATA" work > work/render.log 2>&1
nohup python -m "$m.listen" work > work/listen.log 2>&1
nohup python -m "$m.decide" "$DATA" work > work/decisions.json 2>work/decide.log
nohup python -m "$m.transfer" "$DATA" > work/transfer.json 2>work/transfer.log
nohup python -m "$m.motion" "$DATA" work > work/motion.json 2>work/motion.log
```

To rerun the optional speech check, use libpocketsphinx.so.3 and the [seven English model files](https://github.com/cmusphinx/pocketsphinx/tree/f20ff1b7a5db64c5e892a798479e20df86e79a35/model/en-us/en-us) in `$DATA/acoustic`. The runner checks the hashes archived in the singer checkout.

```sh
nohup python -m "$m.external" "$DATA" work > work/external.json 2>work/external.log
for output in discovery support renders decisions transfer motion motion-key external
do
    cmp "$b/$output.json" "work/$output.json" || exit 1
done
```

The [follow-up key](motion-key.json) identifies the three motion proposals judged H as cases 2, 32 and 38. The four cases still below the listening threshold were E to O at −3, O to A at both shifts, and OU to I at −3. Unedited rollback cannot count as a changed vowel. The original 19 passing cases were not subject to this listening panel. See [UR-V01](../../../../BUGS.md) for the export issue discovered after the measurements and votes were frozen. The original measurements, control runs and first rollback decisions remained available.

## Open question

**Goal** — Preserve natural attacks and vowel transitions across singers and syllable sequences.

**Where I stopped** — The most obvious failures have a pinched, almost R-like onset or a sustained electronic buzz. Template scores missed these defects.

**Clues toward a solution** — One can hear a recognizable vowel and a synthetic excitation simultaneously. The recovery from added time detail was partial. A change of phase was bundled with it.

**Likely unlock** — Collect voiced onsets and connected vowels at several pitches. Vary excitation, envelope motion and phase independently, then test blinded listener preferences with complete singers held out.

## Verified export after UR-V01

[Final decisions and preview checksums](final.json) contain 19 untouched, 13 rank-8, one rank-24, three time-varying and four abstaining cases. Both WAVs regenerated byte for byte on a repeat run. The comparison has four triplets (human reference at its original pitch, old shifted version, proposed shifted version). They are A, I, O, then one rejected A. See the case indices in the JSON.

```sh
nohup python -m "$m.finalize" "$DATA" work previews > work/final.json 2>work/final.log
cmp work/final.json "$b/final.json"
```
