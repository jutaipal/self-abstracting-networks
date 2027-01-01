# Voice pilot · locked comparisons · 2027-01-01

Branch singer-reversible-primitives from signed-recursive-autoseed @ 17c77ada.
Keep v4 as the default and do no training on the demo or any song. Goal is an
opt-in data-derived control layer. Test identity loss and transfer separately.

* Reproduce the 24-file v4 vowel atlas from the matching vocobox mono exports.
  This is provenance checking only. The v4 neural model's other training inputs
  cannot be audited here. Do not use it to measure acoustic generalisation.
* Human vowels from mblackman's 80 ms VocalSet clips. Train f1–4 and m1–6,
  validation f5–6 and m7–8, test f7–9 and m9–11. Five vowels each.
* Onsets from local Flite speech, a synthetic proxy. Train awb and rms, validate
  those same two voices on new words. Reserve slt and kal16 and four unseen
  rhyme sets for test. Avoid kal, a relative of kal16. Never claim this
  establishes human sung consonant recovery.
* Learn shared spectral components, then temporal components and optional
  local refinements. Do not pass class labels to discovery or validation.
  Ground controls and nearest-centroid probes with training labels only.
  Validate using reconstruction error and an explicit complexity charge.
  No input residual in predictions or synthesis. Keep residuals for rollback.
* Test five-way vowel and four-way onset balanced accuracy, pair-restricted
  L/R and M/W, normalized held-out squared error, comparison with raw
  acoustic features, one flat rank-matched projection, time averaging,
  no local splits and v4 envelope. Report failures. Shuffle evaluation labels
  within singer or voice/rhyme plus a conservative speaker-block control.
  These are exploratory exchangeability checks. Four synthetic voices
  cannot establish population generalisation. Primary random seed 72013.
* Render isolated syllables at identical controls and seeds. Check equality,
  movement toward held-out speech contrasts and unchanged unsupported cases.
  Differences alone are insufficient evidence of intelligibility. No test-led
  tuning. Do not promote the learned path to default without listening and
  independent sung consonant evidence.
