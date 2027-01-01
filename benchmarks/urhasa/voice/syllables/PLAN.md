# From vowels to consecutive syllables

1 January 2027. This study uses the original Milk Japanese voicebank by Xepheris in an experimental singing synthesizer. The Vela source includes no human sung consonants. These are pitched phonetic exercises by another voice, separate from Vela. No song, lyrics, accompaniment, melody or pretrained speech classifier. Keep the underlying bank unchanged. Do not publish raw samples.

## Separation

Derive timing and recurrent consonant families from audio. Hide file names, labels, pitch codes and timing tables from the learner. Supply a prior of repeated rhythmic syllables, a bounded range of tempi and a fixed acoustic front end. The recording protocol repeats one consonant per exercise. Repeat patterns are informative and are a possible shortcut. Report this prior and any use of names afterward. Compare timing to the bank's reference positions after freezing. Do not split frames or windows of a line across partitions.

Use three vowel patterns at two pitches for fitting. Hold the E-initial pattern out across all pitches. Test at D4 on a familiar and a new pattern. Count marginals and ordered overlapping k-mers within each recording. Test the value of order by preserving the marginal exactly under shuffling. Compare a global model with an order-aware model. Preserve nulls and name ambiguities. Joint pitch and pattern holdout has only eight lines.

## Synthesis

Attempt unseen sequences with changing consonants, using only the fitting recordings. Preserve the real acoustic path through a consonant, including both adjacent vowels. Join in the voiced regions and score discontinuities. Compare with a context-free join. Render multiple abstraction levels. Use H-ASA to stop on loss of intelligibility or naturalness and retain reversible detail. Disclose how much waveform detail is carried and any post-fit labels used to request a sequence. Blind the listening order, record the impressions before reading the key and retain vetoes. These are subjective model ratings, with no formal naturalness claim.

## Locked extension before G4 scoring

The first 80 lines informed onset and feature engineering, including inspection of timing errors and descriptive transfer. The uncentered induction returned three unusable groups. The follow-up uses recursive paired views centered per (pitch, vowel exercise) panel. Transductive panel membership is available. Training names were inspected during development. Burst weights 0.5, 1, 1.5 and 2 were compared on training partitions. Freeze weight 1. Hold all G4 outcomes for a final test on 16 recordings. Include single-recording controls. Raw exercises share a singer, prompts and recording process. No claim of generalization to other singers.
