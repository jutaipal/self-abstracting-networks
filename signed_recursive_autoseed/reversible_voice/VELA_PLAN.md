# Vela · acoustic feedback pilot · 2027-01-01

Starting bank at 6a78c186f. The singer retains the opt-in interface. This is a
small source-specific diagnostic, with no tuning on evaluation recordings.

1. Measure residuals between rendered and real vowels. Model the human
   reference from five sets of four isolated Vocobox C3 recordings. Use
   a, e, i, o and ou, binding ou to the English oo key. The upstream v4
   atlas already saw these files. They count only as calibration, including
   any within-source selection. Estimate pitch per file, render at matched
   pitches and compare centered log spectra. Fit successive shared and
   low-rank vowel-dependent corrections to the actual output. Allow an
   edit to roll back if validation fails. Stop at three feedback rounds.
   Compare v4, prior learned bank, shared correction and selected model.
2. For consonants compare model and speech onset differences. Use only the
   previous Flite training and validation material for adaptation. Propose
   an adjustment only if it reduces the held-back development gap. Test
   the proposed bank with an independent frozen human-speech recognizer.
3. Freeze before scoring ten external sustained vowels from SpAA-LAB at
   their measured pitches. Primary metric is mean log-spectrum RMSE in
   dB, after removing common gain. Check identity by nearest vowel within
   each reference, including a label permutation that preserves the two
   speaker blocks. Count speakers, not frames. Treat all statistics as
   exploratory. A separate check uses the fixed English CMU PocketSphinx
   model. Decode L/R/M/W given the vowel on a full five-vowel grid at
   MIDI 50, 57 and 64, with two noise seeds. Also decode isolated vowels.
   Count refusals as errors, and report a Flite positive control. The model
   was smoke-tested on eight training words. Keep its evaluation scores
   separate from learning. Test a simple unlearned boost to onset motion.
4. No promotion to default on these metrics. Never use source waveforms
   in synthesis. Provide a fixed-pitch comparison and keep the earlier bank.
   The standing test includes new rendering conditions, not new phonemes.
   This experiment cannot establish human judgments or natural singing.
