# Are the consonants audible?

1 January 2027 · [Training plan](PROTOCOL.md) · [Folds](folds.json) · [Inventory](inventory.json) · [Audit](AUDIT.md) · [Blind-order listening records](joint.json)

**The previous 320/360 was a vowel score. It provides no evidence of consonant production.** The new decomposition identified some repeatable acoustic differences. Using them failed to improve either vowel or consonant transfer over matched controls. In the final six sounds of the listening check, the requested changes in consonant largely vanish. Keep the new model experimental.

## What the earlier preview and scores measured

The [previous preview](../preview.py) reuses one recorded **ma** per consonant bank, then edits A toward E, I, O and U. Martin contributes four edits of an isolated A. Thus eight clips start with the same two recorded M attacks and four have no consonant by design. There is no test of producing different consonants in that file. Matching every segment's digest to its [original key](../key.json) rules out export reordering or a missing audio track. The transfer comparison is a separate experiment.

The [vowel score](../model.py) summarizes the middle of each active unit (48–83% of its duration). It compares the result with the five references **inside the correct onset row**. The row identity is already given. Of the previous 360 cases, 120 had no requested consonant. These contributed 106 of the 320 vowel successes. Replaying all 240 consonant–vowel (CV) edits of the mixed model reproduced the other 214.

| Destructive test on the same 240 requests | Correct vowel, Matteo | Yin | Total |
|---|---:|---:|---:|
| Original render | 94 | 120 | 214 |
| Mute first 30% | 94 | 120 | 214 |
| Mute first 50% | 94 | 120 | 214 |
| Substitute corresponding bare-vowel edit | 99 | 112 | 211 |
| Substitute the next consonant's edit | 102 | 120 | 222 |

[Counterfactual trials](audit.json) verify **every** nearest-vowel label was identical after either muting intervention. RMS distances can move slightly due to overlapping frames and level floors. Cutting half does not guarantee removal of every transition. The matched bare and wrong-onset replacements test the stronger claim directly. The [six-way classifier](attacks.py) assigned a consonant to 10/10 actual bare vowels because it cannot choose absence. Its recognition numbers refer to original bank recordings with known nonempty onsets, never to generated singing. Neither measure can be interpreted as accuracy on whole syllables. See [UR-S02](../../../../../BUGS.md).

The earlier Milk study used a different voice and method. Its 256-request path counts test recorded unit labels and compatible joins. Its separate shuffled listening scores used actual consonant transcriptions. Neither validates these MIT-only transfers.

## Shuffled control panel

I transcribed 70 interleaved clips before opening the key. [Frozen votes](audit-votes.json) distinguish no onset (dash), unknown (question mark) and explicit sounds. [Joint scoring](joint.py) requires both the requested onset and final vowel. An unknown never passes. A missing attack passes only if absence is the requested state. Each PCM segment is verified against its key. This is one model listener, familiar with the inventory and earlier previews. No human panel took part.

| Clips | Onset or requested absence | Final vowel | Both |
|---|---:|---:|---:|
| Original recorded CV controls | 10/12 | 12/12 | 10/12 |
| Original bare vowel controls | 9/10 | 9/10 | 8/10 |
| Earlier preview, recorded M | 8/8 | 6/8 | 6/8 |
| Earlier preview, Martin with no onset | 4/4 | 3/4 | 3/4 |
| Previous editor, sampled CVs | 9/12 | 9/12 | 6/12 |
| Same edits after cutting half | 0/12 | 9/12 | 0/12 |
| Newly transferred attacks onto Martin | 1/12 | 12/12 | 1/12 |

The bare controls produced nine explicit absences and one unknown. Muted clips were audible as vowels. In Martin's new synthesis I heard repeated low tones, sometimes with a nasal or breathy start, and could rarely tell which consonant was intended. The two passes on the same 12 attacks scored 2 and 1 correct. These passes are dependent. They give no evidence of useful consonant synthesis. A spectral average over vowels and a smooth noise envelope may discard short bursts and precise voicing transitions. That is a hypothesis for the production failure. The failure of the previous evaluation to detect it is directly demonstrated.

**Listening guide.** [Consonant-check.wav timing and digests](check.json) start at 0.00 s with edited Matteo, 4.12 s with the initial halves removed, 7.48 s with edited Yin and 11.34 s with the initial halves removed. Each targets BI GO MI NO PI RO. At 14.58 s the held Martin vowel is given six synthesized attacks targeting BO GO MO NO PO RO. The controls use the exact scored edited clips. Original bank samples are excluded from the preview.

## What urH-ASA learned

The [induction code](derive.py) starts with the existing 70 overlapping smoothed spectral measurements. It receives bank and repeated exercise alignment, without names of the vowels or consonants at grouping time. For each frequency, two correlated views measure mean and median responses across contexts after removing each context's mean over slots. [UrHASA.primitives](../../../../../san/hasa/urhasa/primitives.py) seeks concordant partitions of those response curves. It tries the finest scale first, then averages 2, 5 or 10 neighbouring measurements if concordance fails. The exact matcher is limited to at most seven groups. This is discovery within a supplied acoustic representation. It does not infer language or all phonemes from unsegmented audio.

Sharing and bank-specific detail are compatible. For each group, estimate squared errors while omitting a complete context. Omit the matching context from the other banks when available. Predicting the centred difference from other banks better than zero gives evidence of a shared component. A bank's own remaining contexts beating the pooled estimate gives evidence of local detail. A family can pass both checks (mixed), either or neither. Zero is the break-even gain. Small effects near zero remain uncertain. Language, microphone, cuts and individual identity are confounded.

The [descriptive inventory](inventory.json) was built after strict held-bank evaluation. It found two groups for each task. Frequencies here are bin centres. Smoothed filters overlap. Gain is mean squared dB saved against zero for transfer or against pooling for local correction.

| Response | Centres in Hz | Transfer gain | Local gain | Interpretation |
|---|---|---:|---:|---|
| Vowel | 675–1,950 | 32.65 | 12.48 | Strongest shared response, substantial local detail |
| Vowel | 225–600 and 2,025–5,400 | 5.39 | 5.15 | Both |
| Early onset relative to vowel | 225–900 | 7.56 | 6.05 | Both |
| Early onset relative to vowel | 975–5,400 | −4.90 | 0.43 | Transfer failed, weak local gain |

[Individual contrast analysis](contrasts.json) is exploratory. E/I, I/O and I/U transferred in both groups in all three bank directions. A/E favoured local detail on average, with particularly poor transfer to Martin. B/P had positive transfer gain in both groups and directions. M/N, B/R and G/P favoured local detail in both groups. These are predictions of acoustic differences. They do not establish intelligible consonants. Among all whole-label permutations the observed vowel alignment ranked 1/120 for Matteo–Yin, 6/120 for Matteo–Martin and 7/120 for Yin–Martin. Consonant alignment ranked 49/720 for Matteo–Yin. No per-contrast significance claims follow from selecting examples.

## Whole-bank transfer

Use the [same pinned data and notices](../README.md) and exclude all source rows of each held voice from learning the groups, templates and weights. Each vowel request supplies one source recording and the two vowel identities. Only scoring sees the other test sounds. The [matched editor](vowels.py) uses the same iterative filter in each new condition. It predicts a target spectrum by adding a fraction of the source's deviation from the training source template to the training target template. In each family this fraction minimizes squared cross-prediction error across distinct slots when training banks take turns as pseudo-test voices. The bound is zero to one. The baseline retains 25%. The older one-pass filter had a distinct gain limit and update rule.

| Rule | Matteo / 140 | Yin / 140 | Martin / 80 | Total nearest / 360 | Mean bank error in dB |
|---|---:|---:|---:|---:|---:|
| Prior one-pass pooled editor | 37 | 0 | 3 | 40 | 7.13 |
| Same iterative filter, fixed 25% | 78 | 55 | 16 | 149 | 6.85 |
| One learned fraction | 79 | 45 | 22 | 146 | 6.74 |
| Learned urH-ASA families | 72 | 50 | 21 | 143 | 6.85 |
| Shuffled placement of fractions | 85 | 51 | 22 | 158 | 6.59 |
| Separate fraction per bin | 75 | 60 | 20 | 155 | 6.91 |
| Later contrast-specific gate | 44 | 32 | 18 | 94 | 7.39 |

[Trial log](vowels.json) and [secondary gate](gated.json). The gain over 40 comes from a different editing rule. Family weighting won 17 edits against the fixed setting but lost 23. A single randomized placement outscored the learned placement. It is a negative control, not a recommended rule. The later gate abstained fully in 98 cases. This rules out using that hard veto on weak evidence in the current panel. Effects are dependent within recordings.

[Consonant recognition](attacks.json) has two directions and only one donor bank with consonants per direction. The earlier combined spectral and ordered k-mer score was 9/60, relative spectral, energy, noise, tilt and periodicity features gave 19/60, and weighting groups by withheld-vowel stability gave 18/60. Shuffling spectral assignments also gave 18/60. In one direction the paired views supported no subdivision. The six-way null expectation is 10/60. In the two learned directions 110 and 87 of 720 row permutations reached at least the observed score. The gain over the earlier features cannot be attributed to the learned split.

[Audible transfer](listen.py) uses the two consonant banks as donors for Martin, who has no reference consonant recordings. It estimates temporal spectral changes, energy and aperiodicity from recordings, then uses Martin's own steady vowel and seeded noise for excitation. The restricted version transfers consonant-specific spectral differences only where cross-bank prediction beats zero. There is no donor waveform splice. In the [first shuffled panel](audition.json), pooled attacks scored 1/12, restricted attacks 2/12. Vowel endings scored 10/12 for both fixed and learned families, with no confident human-quality ratings. These 12 vowel cases are a selected A-source subset. The two outcomes measure different things.

[Paired preview timings](audition.json) for Unseen-voices-AB.wav give the baseline first within each pair. Matteo starts at 0.00 s, Yin at 5.47 s and Martin at 10.92 s with E I O U. B G M N P R on Martin's A start at 24.19 s, and on O at 35.63 s.

## Reproduce

The existing [MIT bank loader](../data.py) verifies all 28 source paths and 90 unit identities. The prior dataset has already informed engineering. A bank is the unit of exclusion, without proof of performer independence. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and one BLAS thread. Base seed 71603. Auditions add 1 and 2, excitation adds 3 plus the vowel index, and the audit adds 401. Listener judgments are saved for replay. The two scripts check model parameters, all comparisons, every scored clip and both final WAV hashes. Obtain Three-voices.wav from the prior [replay](../replay.sh). Do not distribute the raw listening controls.

```bash
p=benchmarks/urhasa/voice/multisinger/sharing
nohup bash "$p/replay.sh" /path/to/banks /tmp/voice-sharing > sharing.log 2>&1
nohup bash "$p/audit.sh" /path/to/banks /tmp/voice-sharing /tmp/mit-voices/Three-voices.wav > audit.log 2>&1
nohup python -m unittest discover -s tests -p 'test_urhasa_voice_sharing.py' > checks.log 2>&1
```

[UR-S01 and UR-S02](../../../../../BUGS.md) cover the corrected analytic test expectation and the evaluation gap. The earlier studies are unchanged. Keep attack recognition, target vowel, joint identity and human quality separate. Count unknowns and missing attacks as failures on requested CVs.

## Open question

**Goal** — Predict an audible consonant on an unseen singer while retaining that singer's voice.

**Where I stopped** — The current profiles can remove or blur the information needed to distinguish consonants. There is no third bank with both real CV targets and comparable timing here.

**Clues toward a solution** — The original tokens were distinguishable. Deleting the attack defeated listening without changing vowel identity scores. Preserve the short release, the transition into periodic voicing and the following vowel as separate measured events.

**Likely unlock** — Acquire a third MIT voicebank with matched connected attacks and independent human transcripts. Evaluate frozen, randomized onset identification with bare-vowel, wrong-onset and deleted-attack controls before evaluating whole phrases.
