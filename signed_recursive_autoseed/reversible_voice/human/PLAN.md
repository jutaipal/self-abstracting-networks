# Human voice first · Vela · 1 January 2027

Use isolated, single sustained vowels from one human singer, Vocobox Martin
at C3. No songs or accompaniment. Store a waveform-level correction to undo
lossy abstraction exactly, but keep this side information out of all edits.
Measure byte counts including the learned basis. Evaluate the lossy path alone.

1. Align pitch cycles, learn an ordered waveform basis and discard successively
   smaller modes, then flatten pitch and dynamics. Listen in descending detail
   on the first A recording. Backtrack one tested step at the first clear loss
   of vocal naturalness. This is a subjective, unblinded choice, not a MOS.
   Verify naturalness on a second take. Freeze before editing.
2. Change pitch by −3 and +4 semitones. Report cents error and duration
   against both untouched audio and a naive playback-rate baseline. Keep
   source-dependent time variation. Compare the same levels on all five vowels.
3. Learn vowel contrasts on the first three sorted takes per vowel. Hold the
   last take out of the edit dictionary. Change the vowel while keeping the
   source timing, including a crossed pitch change. Evaluate against held-out
   vowel templates and an external recognizer. Use shuffled groundings and
   no-edit controls. Takes share singer and session, and old experiments used
   recordings from this collection. No claim of new-singer generalization.
4. Probe consonant–vowel syllables separately. No human sung consonants are
   present here. Declare any added onset source, listen to the result and
   report failures, even if the measured pitch is correct.
5. Archive code, seeds, listening choices, compact packet and provenance.
   Do not change the existing renderer or enable a new default.
