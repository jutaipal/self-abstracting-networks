# MIT voicebank transfer pilot · 1 January 2027

Train a new acoustic editor from scratch. Keep the prior Milk model and its codebook, recordings, selections and learned weights out. Use only the three pinned data repositories in [sources.json](sources.json). The two new voicebanks are published as virtual singers. Their makers' identities and the human origin of every sound cannot be independently established here.

## Admission

Require a data release whose published licence is MIT, direct provenance, matching credits, a bank-specific terms check and matching source digests. Keep licence notices. No approval by name, topic tag, wrapper code licence or automated keyword matching. Read files from the original repository trees. Do not extract executables, publish voice recordings or use pretrained weights.

- Matteo and Yin Xinglan Japanese are voicebank releases. Confirm their root notices against the archive credits. Matteo's internal readme credits Pyramid Softwares and character.txt names Matteo Domolo. Yin credits Zaiyi. Neither archive provides a separate restrictive licence. Martin is from the Vocobox human voice dataset. Map French OU to the broad U slot, excluding French U.
- Exclude Milk, VocalSet and Haruno Nue. In particular the latter's bank contains a separate terms file even though GitHub shows MIT. Exclude song collections and unverified mirrors.
- Before fitting, check all hashes and reject duplicate selected audio. Take the matching five vowels with a bare onset or b, g, m, n, p and r in each new bank, for 35 units each. This complete subset excludes long, mixed or incomplete rows such as Yin's k. Take four renditions per vowel from Martin. No fabricated training syllables. Names and Matteo's provided segmentation are available. The data contain isolated attacks and vowels, with no trustworthy connected VCV targets.

## Frozen comparison

Test the hypothesis that pooling voicebanks improves a learned vowel change on another voice. Fit centred spectral profiles within each onset row, pool per voice, then give voices equal weight. Use whole-bank exclusion. The request supplies the source and target vowel and keeps the attack. Test every ordered vowel substitution in each complete row. Compare pooled predictions against unchanged source, each single training voice and all consistent permutations of the five vowel labels. The primary outcome is steady spectral shape error in dB per target, first averaged within each held bank, then equally across banks. Evaluate actual rendered changes separately from latent predictions. Changing a voice successfully in the spectral proxy does not establish a natural result.

Compare whole-token and ordered acoustic-state statistics for consonant transfer between the two consonant banks. Preserve token boundaries. Inspect recovery by paired-view abstraction separately from label-assisted editing. No claim of unsupervised naming. Use seed 21403 and exact replay. Final production parameters can see all three banks only after the held-bank calculations. Save directory provenance, parameters and raw predictions. Votes from the earlier study cannot be reused.
