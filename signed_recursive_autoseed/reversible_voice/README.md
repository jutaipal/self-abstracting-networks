# Reversible acoustic controls for H-ASA Singer v4

The v4 renderer discards a distinction it needs. At matched controls, L and R
use the same parameters. M and W have different class names but the renderer
ignores that field. Both pairs produce identical samples even with the v4
residual active. The opt-in controller changes the spectral trajectory before
the residual is predicted. The original path remains the default.

## Evidence on 1 January 2027

The [plan](PLAN.md) was committed before fitting. At three pitches and three
seeds, the number of identical L/R and M/W pairs fell from **18/18 to 0/18**.
Seeds vary the noise at the same settings. These are regression checks, not
18 independent listener trials. With no edits for S/SH, both versions distinguish
that control pair. At a separate pitch, unsupported S/SH and a consonant
cluster matched the original sample for sample.

Across eight held-out voice/rhyme groups, the rendered L/R and M/W directions
had mean cosines **0.455 and 0.355** with the corresponding Flite acoustic
differences. The sign was positive for each comparison. All pitches reuse the
same speech references. Acoustic agreement is encouraging, but neither
intelligibility nor naturalness was measured.

| Nearest training centroid | Human vowels, 5-way | Flite onset, 4-way | L/R only | M/W only |
|---|---:|---:|---:|---:|
| Common root | 6/30 | 8/32 | 8/16 | 8/16 |
| v4 envelope averaged over time | 12/30 | 15/32 | 9/16 | 13/16 |
| Mean of new frames | 12/30 | 14/32 | 10/16 | 10/16 |
| All 576 grid values | 12/30 | 17/32 | 11/16 | 11/16 |
| Flat PCA of equal rank | 12/30 | 17/32 | 11/16 | 11/16 |
| Two levels without local corrections | 12/30 | 17/32 | 11/16 | 11/16 |
| Two levels with validated local corrections | 12/30 | 17/32 | 11/16 | 12/16 |

The probes classify external audio. The legacy row is a feature baseline,
not a v4 recognizer. Compression retained the raw probe's overall accuracy.
There is **no evidence of a classification advantage over flat PCA**. In
particular, M/W lost one correct answer compared with the legacy envelope.
M was recognized only 2/8 times in the four-way task. Human E and O were
each identified in 1/6 cases. All predictions are in [vowel.tsv](results/vowel.tsv)
and [onset.tsv](results/onset.tsv).

* Held-out SSE relative to the training mean was 5.76% versus 5.81% for
  flat PCA on vowels and 29.19% versus 30.27% on speech. Removing the sole
  accepted local split reduced speech error further to 28.93%. The split
  helped validation and failed to transfer in reconstruction. It remains
  in this frozen pilot. No selection on the test set.
* Exact class-name permutation tails, blocked by held-out speaker, were
  0.000822 for vowels and 0.03125 for onsets against chance. These exploratory,
  unadjusted tests require exchangeability within speakers. They do not test
  superiority to PCA. Two test TTS voices share an engine. The voice/rhyme
  randomization in [metrics](results/metrics.json) makes a stronger independence
  assumption. Per-clip predictions, label directions and data origins matter
  more than a small p-value here.
* No repeated decoded clip hash. [Lagged correlation check](results/neighbors.json)
  found six test vowels with absolute normalized cross-correlation at least
  0.95 to training or validation clips. The highest pair comes from different
  singer IDs, with spectral peaks at 723 and 722 Hz. Shared periodic structure
  or source overlap cannot be ruled out. A post hoc exclusion gives 11/24.
  Maximum onset correlation was 0.623. No score was used for retuning.

## What came from the data

1. Extract 12 log spectra on 48 frequency bands. Time alignment and smoothing
   are fixed engineering choices. Discover spectral components by PCA on
   training frames. Learn temporal components from the sequences of coordinates.
   Choose each rank by the smallest validation relative squared error plus
   0.01 per component. This is a heuristic resource charge.
2. Propose two-way splits in the retained code. Learn the mean discarded
   detail per child on training data. Accept only if validation SSE falls by
   over 0.002 times total validation SSE around the training mean, subject to
   support limits. Children can split again. Undo a split by setting depth
   to zero, or remove modes and expand again from the same packet.
3. The final codes have 15 scalars for vowels and 11 for onsets. This excludes
   shared parameters and any retained detail. At full depth, the optional
   saved difference restores the **acoustic grid** to within 2.3e-16.
   Phase and waveform detail lost during extraction are outside this guarantee.
   The prediction and synthesis paths cannot access that difference.
4. Only after discovery, bind training labels to projected means. For onsets,
   subtract the common trajectory. For supported vowels, replace the v4
   contrast with learned colour around its global envelope. Short transitions
   taper within 160 ms. The original pitch, noise, lyric parser, timing and
   v4 residual remain. Phoneme names, alignment and the number of lexical
   categories are supplied. This does not uniquely identify vocal anatomy.
   The pilot does not learn singer-specific or pitch-conditioned articulation.

## Reproduce from the repository root

Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The four grid archives are
sufficient to refit without network access or a GPU. Each contains grids in
the order of the corresponding split in its TSV. Discovery sees only training
and validation grids. Seed 72013. A second full run matched the two training
archives, JSON files and TSVs byte for byte. The full replay took about 30 s
on one CPU thread including speech preparation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mod=signed_recursive_autoseed.reversible_voice
nohup python3 -m unittest -v "$mod.test_voice" > voice-tests.log 2>&1
nohup python3 -m "$mod.refit" bank.json > refit.log 2>&1
nohup python3 -m "$mod.listen" Voice-AB.wav --bank bank.json > listen.log 2>&1
```

The file contains two groups of separate LA, RA, MA, WA tokens. Original
first, learned second. The test uses a fixed pitch and seed with no vibrato
or stereo widening. It is an unblinded diagnostic. In existing Python code,
pass a loaded bank to the engine as follows.

```python
from signed_recursive_autoseed.hasa_singer import HASASingingEngine
from signed_recursive_autoseed.reversible_voice.controls import Controls
engine = HASASingingEngine(learned_voice=Controls.load("bank.json"))
```

The NumPy backend reads only the six known weight arrays in the pinned v4
checkpoint. It was checked against direct convolution. PyTorch was unavailable,
so equivalence to a live PyTorch run is unverified. Existing torch installations
keep their normal backend. Use numpy_inference=True to reproduce this pilot.
The isolated 24-token atlas check matched all 288 entries at saved precision.
The additional material used for the upstream neural weights was not available.
Those weights are used in rendering only, never in the independent probes.

### Refit with new recordings

Pass `--manifest inputs.tsv` to the refit command. Use columns `task`, `split`,
`speaker`, `label`, `path` separated by tabs. Each path is a mono 16-bit WAV
relative to that manifest. For `onset` use an isolated syllable labelled by
onset, for example l, r, m, w. For `vowel` use a steady token labelled a, e,
i, o or u. Supply train and dev singers separately. Test rows are skipped.
Provide balanced material across pitches and vowels. Unspecified tasks reuse
the archived training grids. The saved model contains no waveforms. Run
`--depth 0` to suppress the local split. Controls are calibrated for the
observed lexicon. New articulations need separate checks before use.

### Full raw-data audit and credits

Use the following two **data** checkouts and FFmpeg 7.1.6 with libflite to
repeat preprocessing. The directories are relative to the repository root.
Only isolated vowel sounds are read. The source recordings are not redistributed.

* `vs/` is [mblackman/vocalset-vowel-voicebanks](https://github.com/mblackman/vocalset-vowel-voicebanks/tree/c48ab544e94e9788fec11be52b365026bb4a017c).
  Derived from Wilkins, Seetharaman, Wahl & Pardo (2018), [VocalSet: A Singing
  Voice Dataset](https://zenodo.org/records/1442513), ISMIR, under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream bank
  trimmed, faded and normalized 100 clips of 80 ms. Here they were resampled
  and converted to log spectra and derived controls. Ten training, four
  validation and six test singers are disjoint by source ID.
* `box/` is [vocobox/human-voice-dataset](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4)
  for the 24-token provenance check only. File hashes are in metrics.json.
* [Flite](https://github.com/festvox/flite) provided synthetic speech. The
  training voices awb and rms were used with new words for validation.
  Test voices slt and kal16 used four held-out approximate rhyme groups.
  Pronunciation differences, invented words and shared tooling are possible
  confounders. The grid archives include features derived from these utterances.

```bash
nohup python3 -m "$mod.pilot" --data . --out replay > replay.log 2>&1
nohup python3 -m "$mod.audit" --data . --out replay > neighbors.log 2>&1
```

## Open problem

**Goal.** Recognizable sung consonants on fresh singers and pitches.
**Where I stopped.** The recovered human material contains only sustained
vowels. No matched human sung consonants or blind human judgments were available.
**Clues.** The old model erased contrasts before the neural network. Adding
a learned trajectory restores an acoustic difference. A local split appeared
useful on dev but worsened reconstruction on new voices.
**Likely unlock.** Replace the Flite bank with several singers performing
crossed consonant, vowel, pitch and intensity conditions. Hold out whole
singers, recording sessions and combinations. Compare flat and hierarchical
controls at the same cost, blind the syllable order and score transcription.
Retire the fixed alignment if a learned alignment transfers better. This
voice-specific diagnostic makes no cross-domain architecture claim.

## Follow-up

[Vela integration and acoustic feedback](VELA.md) adds an opt-in onset-only preset, a frozen English speech critic and a replay against real sustained vowels.

[Start with real sung vowels](human/README.md) tests progressive waveform abstraction, backtracking and direct pitch and syllable edits. It is an independent experiment and leaves Vela's default path unchanged.
