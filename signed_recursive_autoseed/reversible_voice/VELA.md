# Vela · integration notes and evidence

1 January 2027 · singer-reversible-primitives · CPU pilot

## For Gemini

Use the complete branch through **0e6d4225d64aa9d69544506daf8bf09d442ef4cb** or
a descendant. It includes H-ASA Singer v4 at `17c77ada` and the previous
acoustic bank at `6a78c186`. Fetch the whole branch. The final commit alone
depends on earlier model code, frozen weights and control banks.

```python
from signed_recursive_autoseed.hasa_singer import HASASingingEngine
from signed_recursive_autoseed.reversible_voice.vela import Vela

singer = HASASingingEngine(learned_voice=Vela.for_singing())
```

When running inside `signed_recursive_autoseed`, import from `hasa_singer`
and `reversible_voice.vela` instead. Pass the desired nucleus as the existing
`vowel` argument for unknown lyrics. The upstream lyric lexicon remains
limited. The source branch and renderer default have not changed. This
preset retains the learned L/R/M/W onset updates while reverting the global
source and vowel edits. Use `Vela.load()` only to reproduce the full candidate.
Use `Vela.load().rollback()` for the previous learned bank and omit
`learned_voice` for original v4. No retraining or speech recognizer is
needed for playback. The numerical checks used `numpy_inference=True`.

## Decision

The initial [locked plan](VELA_PLAN.md) used feedback from actual renders.
The hypothesis was that better agreement with a recorded singer would
generalize. It failed for global spectral error. Separating the edits made
it possible to retain an onset benefit.

| Stage | Previous bank | Full correction | Onset only |
|---|---:|---:|---:|
| Dev vowel error, dB | 8.50 | 4.90 | 8.50 |
| External sustained speech, dB | 9.00 | 9.77 | 9.00 |
| Previous held-out singing clips, dB | 10.32 | 10.84 | 10.32 |
| New onset trials correct | 56/160 | 78/160 | 77/160 |
| Rejections among those trials | 1 | 6 | 2 |

Isolated vowels in the onset-only preset are identical to the previous bank
by construction. Their scores are carried over. This does not guarantee
identical later frames in syllables that start with a consonant. The
time-dependent residual network and normalization can affect those frames.

The speech critic is the pretrained [PocketSphinx English acoustic model](https://github.com/cmusphinx/pocketsphinx/tree/f20ff1b7a5db64c5e892a798479e20df86e79a35/model/en-us/en-us)
with a uniform forced-choice grammar and a fresh decoder per trial. No
updates were fitted to its scores. It identifies one of L/R/M/W with the
vowel supplied, or one of five isolated vowels. Refusals count as errors.
The Flite control scored 7/8 on spoken words. These results do not measure
unconstrained transcription, listener preference or natural singing.

* [Initial sweep](vela_results/asr.json) at three pitches, five vowels and
  two seeds gave 24/120 for v4, 45 for the previous controller, 39 for a
  doubled onset contrast, 49 for full vowel/source changes without new
  onset motion, and 65 for the complete model. Bare-vowel decoding was
  weak at 7/30 for the previous bank and 8/30 for full Vela. This limits
  confidence in a speech-trained critic at singing pitches.
* [Second sweep](vela_results/transfer.tsv) used pitches 52, 55, 60 and 62,
  lengths 0.32 and 0.64 s, seed 79307. This comparison was designed after
  seeing first-stage failures. It uses fresh renders with the same critic
  and classes. The onset-only model corrected 27 mistakes and introduced
  six. L/R/M/W changed from 9/16/22/9 to 10/34/24/9 correct out of 40 each.
  R accounts for 18 of the 21 additional hits. One pitch lost one correct
  response. Full Vela gained one more hit overall but lost 15 prior hits.
  The stage preset favours retention and stable isolated vowels.
* Under all 24 consistent relabellings of the four onsets, 1/24 matched
  or exceeded the onset-only identity score. This checks correspondence,
  not superiority. The 160 correlated stimuli are not 160 independent
  human subjects. No inference of population significance is warranted.

## What changed in the model

1. Estimate a human spectral target at each recorded pitch from five sets
   of four isolated [Vocobox](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4)
   vowel recordings. Three takes supply residuals and a fourth screens
   edits. This singer already contributed to the upstream atlas. All
   within-source numbers are calibration. Bind French ou to oo and omit
   the distinct French u. Measure the 200 ms central log spectrum after
   removing overall gain, report mean per-token RMS in dB on sampled
   bands between 140 and 5400 Hz.
2. Feed the residual between reference and synthesizer output back as a
   shared correction plus nested principal components of the remaining
   differences. Screen ranks by dev error plus 0.12 dB per vowel mode or
   0.04 per onset mode. Require 0.03 dB additional gain. Retain up to
   three rounds. Onset targets are differential trajectories learned
   from the previous synthetic Flite training voices. No claim of
   recovery of the vocal tract or of unsupervised phoneme naming.
3. The [first fit](vela_results/pre_source.json) retained excess energy
   near 2–3 kHz. A development-only follow-up tested breath, harmonic slope
   and bandwidth one at a time. A quarter of the breath amplitude and a
   cap of 64 harmonics below 7.4 kHz helped this particular low voice.
   Changing the slope hurt. Source tuning alone gave 6.56 dB and one
   shared spectral correction sequence gave 5.96 dB. Full feedback gave
   4.90 dB. The [source scan](vela_results/source.json) and
   [rank choices](vela_results/development.json) preserve unsuccessful edits.
4. On [ten new sustained vowels from two speakers](https://zenodo.org/records/17611711),
   synthesized at matched measured pitch, the nearest of five rendered
   vowel spectra matched the human token 8/10 times for full Vela and 5/10
   for the previous controller. This acoustic matching score is distinct
   from recognition. Full Vela worsened absolute error in both speakers.
   The first fit without source edits reached 8.60 dB but worsened
   held-out singing to 10.94 dB. The [singing replay](vela_results/singing.tsv)
   uses the previous 30 VocalSet test clips from six singers. It is an
   exploratory follow-up using the same IDs. Full correction helped four
   singers and hurt two substantially. The original human calibration
   pitches cover only 125–130 Hz. Applying that timbre universally was
   a poor assumption.
5. A regression test found a finite-window pitch bias of 0.240 Hz at
   127 Hz. The estimator now normalizes autocorrelation by overlapping
   signal energy. The archived fit remains frozen. Rechecking the external
   comparison with normalized pitch gives 9.00 versus 9.76 dB, the same
   conclusion. The largest calibration pitch shift was 0.148 Hz. Compare
   [original](vela_results/external.json) and [corrected](vela_results/normalized/external.json)
   outputs. The separate 80 ms singing replay uses its own wide-range
   autocorrelation estimate.

## Reproduction

From the repository root with NumPy and SciPy as in [the previous pilot](README.md).
The saved checkpoints, seed and audio-level tests require no network access.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=signed_recursive_autoseed.reversible_voice
nohup python3 -m unittest -v "$m.test_voice" "$m.test_vela" > tests.log 2>&1
nohup python3 -m "$m.hear_vela" Vela-AB.wav > listen.log 2>&1
nohup python3 -m "$m.feedback" --out replay-vela > fit.log 2>&1
```

The 5.89 s A/B file plays LA RA MA WA at a single pitch, first the prior
bank, then Vela onset-only. The fit reuses saved training grids and the
fixed calibration summaries. The pre-source fit is retrievable at
`40b0fb17`. To recompute the original calibration from raw data add
`--data . --legacy-pitch` with the Vocobox checkout in `box/`.

For the independent evaluation use `libpocketsphinx.so.3` and the seven
model files listed in [critic_hashes.json](vela_results/critic_hashes.json)
in `acoustic/`. Use the WAVs at
[SpAA-LAB](https://github.com/SpAA-LAB/Vowels-Recordings/tree/ffadb057fad45d2d4ee924285c8604778a7ca2cf)
under `external/`. Keep the previous pilot's `vs/` and `flite/` data.
The existing [VocalSet attribution](README.md) applies to all derived outputs.

```bash
nohup python3 -m "$m.check_vela" --data . --out replay-vela --legacy-pitch > audit.log 2>&1
nohup python3 -m "$m.check_vela" --data . --out replay-vela/normalized --vowels-only > hz.log 2>&1
nohup python3 -m "$m.singing_check" --data . --out replay-vela > singing.log 2>&1
nohup python3 -m "$m.transfer" --acoustic acoustic --out replay-vela > onset.log 2>&1
```

## Open problem

**Goal.** Generalize beyond one low singer and a speech critic.
**Where I stopped.** Human sung onsets, perceptual scores and independent
speaker-by-pitch coverage remain unavailable.
**Clues.** Most gain lies in R. W remains weak, and good vowel matching can
coexist with poor timbre transfer.
**Likely unlock.** Record balanced L/R/M/W with vowels across independent
singers and pitches, then compare onset-only, full and pitch-conditioned
controllers in blinded transcription. Preserve original baselines.
