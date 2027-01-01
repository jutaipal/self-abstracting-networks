# Can a translated edit keep its meaning?

[Training on three MIT voicebanks](multisinger/README.md) compares whole-bank transfer with adapting the editor to known voices. It includes the fitted profiles, release hashes, notices and a local replay.

[Consonants and vowel transitions in sung exercises](syllables/README.md) compares supplied and inferred identities under the same H-ASA listening rule. The source is Milk by Xepheris, a different voice from Vela.

[Learn vowel primitives and backtrack on the 21 rejected edits](recovery/README.md). This follow-up separates acoustic success from shuffled listening judgments.

1 January 2027 · [Implementation](https://github.com/jutaipal/self-abstracting-networks/commit/9023b101652ddeadf5c16234c3ddcce32081ebc6) · [H-ASA rollback](https://github.com/jutaipal/self-abstracting-networks/tree/3a36c761beca285214a4284486af7b68a53b2d8e/benchmarks/perceptual_voice) · [Observations](effects.json) · [Decisions](results.json)

**The dictionary was recovered. The rendered vowels remain unreliable.** The unique best assignment recovered all seven hidden controls. On 40 previously unseen combinations of pitch and vowel change, all pitches stayed within five cents of the target and duration was exact. Only 19 passed both spectral vowel checks. This is a one-singer engineering test. It provides no new listener judgments.

## API

Use `UrHASA.interventions` to match two supplied action vocabularies through their measured effects on shared cases. The ordered coordinates here are pitch difference in cents, vowel and duration in samples. This example uses two controls.

```python
from san.hasa.urhasa import UrHASA

left = {"take1": {"up": (400, "a", 40000), "i": (0, "i", 40000)}}
right = {"take1": {"q": (1, "i", 40000), "r": (397, "a", 40000)}}
bridge = UrHASA.interventions(left, right, tolerances=(10, None, 0), max_errors=0)
assert bridge.translate(("up", "i")) == ("r", "q")
assert bridge.translate(("r", "q"), reverse=True) == ("up", "i")
rendered = {("r", "q"): (399, "u", 42000)}
audit = bridge.check(("up", "i"), group="take2", expected=(400, "i", 42000),
                     measure=rendered.__getitem__)
assert audit.passed == (True, False, True)
assert audit.released is None
```

Use the measured whole edit for release. A successful dictionary round trip only verifies the token mapping. The evaluator receives a proposed destination program and must run without publishing its output. The caller is responsible for genuine group separation and independently measuring what the source program should do. The API rejects a calibration group ID in a check. It cannot detect the same recording under a different ID.

The [matcher](../../../san/hasa/urhasa/interventions.py) scores all bijections by coordinate mismatches, keeping every one within `slack` of the best and under `max_errors`. A missing measurement masks the coordinate for that entire calibration group. A missing value at evaluation fails its check. An ambiguous or unknown action raises `Untranslated`. Contradictions above budget raise `Inconsistent`. The permutation limit aborts the search before enumeration. This small empirical method assumes one-to-one action correspondences. For finite semantic certificates and experiment planning see [UrHASA.noisy](../noise/README.md). This branch also exports the same opt-in `san.hasa.backtrack_perceptual` controller as H-ASA. Existing orchestrator and writer defaults are unchanged.

## Protocol and evidence

[observe.py](observe.py) uses the singer pilot's frozen rank 8. No residual is available to the editor. For each of five vowels use the first two sorted recordings for the edit palette and spectral reference centroids, the third for individual edits and the fourth for compositions. All 20 takes share singer and session. Earlier studies used this corpus, including some takes for rank selection. The split isolates the current correspondence fit and composition probes only.

* **Calibration** — Seed 71023 permutes seven acoustic control IDs. Each of ten cases supplies seven single interventions. The fitter sees paired cases and action effects, with no key. It compares all 5,040 assignments against the requested vowel, pitch change of −300, 0 or +400 cents (10-cent tolerance), and exact sample count. Budget 35 coordinate mismatches, slack zero. The best had 7/210 mismatches and remained unique with one extra mismatch allowed. Duration is constant and contributes no identification.
* **Controls** — The seven translations matched the hidden key in both directions. Destroying the key affected only scoring. Removing vowel evidence left 120 compatible bijections. Both pitch shifts were still identifiable. The five vowel translations and all mixed requests then lacked unanimous support. Key recovery depends on supplied actions, aligned examples and measured coordinates. This experiment learns a permutation, leaving discovery of phonetic units and languages open.
* **Transfer** — The individual and combined conditions have disjoint source takes. Each combined edit modifies a rank-8 packet by changing its pitch clock and applying a vowel contrast. The paired operation was absent during fitting. The table excludes the 15 identity-vowel requests, which are recorded separately. Each figure counts edits, with multiple edits per recording.

| Request | Pitch within 10 cents | Expected vowel | Duration exact | All three | Unedited passes |
|---|---:|---:|---:|---:|---:|
| Pitch alone | 10/10 | 10/10 | 10/10 | 10/10 | 0/10 |
| Changed vowel alone | 20/20 | 18/20 | 20/20 | 18/20 | 1/20 |
| Both changed | 40/40 | 35/40 | 40/40 | 35/40 | 0/40 |

On joint changes the median absolute pitch error was 1.22 cents and the worst was 4.89 cents. The first spectral observer classified 10/10 untouched validation and test vowels correctly. All five joint failures were intended I heard by that classifier as U. Only 3/8 I requests passed. The editor and this observer use different features but share template recordings, which can exaggerate apparent fidelity.

**Post hoc cross-check** — Freeze the map and renders. Replace the spectral references with third takes, disjoint from fitting and the compound test. That observer recognized 5/5 raw compound sources but passed only 24/40 edits, including zero of eight each for A and O. Both spectral observers agreed with the target on 19/40. The English PocketSphinx model reached 8/40 and only 1/5 raw. Its poor raw score limits interpretation. A pitch-only release rule would have accepted all 40.

With the intended label of each vowel permuted as one block across sources and shifts, the first observer averaged 8/40 correct over all 120 permutations. The fractions matching or exceeding the observed counts were 1/120 for the first observer, 4/120 for separate templates and 77/120 for PocketSphinx. These are descriptive label-shuffle checks on a shared session. They cannot establish generalization across singers. The split, palette and references differ from earlier vowel comparisons, so these scores do not establish improvement over Vela.

## Reproduce from the branch root

The portable replay uses the saved measurements. It needs no audio, speech decoder or Google service. The replay test compares the entire decision record and corrupts the hidden key as a leakage control.

```sh
nohup env PYTHONPATH=. python benchmarks/urhasa/voice/replay.py > results.json 2> replay.log
cmp results.json benchmarks/urhasa/voice/results.json
nohup python -m unittest discover -s tests -p 'test_urhasa*.py' > ur-tests.log 2>&1
nohup python -m unittest discover -s tests -p test_perceptual.py > gate-tests.log 2>&1
```

For waveform regeneration set `$SINGER` to [the original code at 9ffc540d](https://github.com/jutaipal/self-abstracting-networks/tree/9ffc540dda6218e63f6bd28ceeaf0567703a47e0). Put [Vocobox](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4) in `$DATA/box` and the [English model](https://github.com/cmusphinx/pocketsphinx/tree/f20ff1b7a5db64c5e892a798479e20df86e79a35/model/en-us/en-us) in `$DATA/acoustic`. The run used libpocketsphinx.so.3, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The two runs matched on all original measurements to six decimal places in cents. Only the second run adds the independent observers.

```sh
nohup env PYTHONPATH="$PWD:$SINGER" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/urhasa/voice/observe.py "$DATA" > effects.json 2> observe.log
cmp effects.json benchmarks/urhasa/voice/effects.json
```

## Open question

**Goal** — Translate previously unheard syllables while preserving singer identity and naturalness.

**Where I stopped** — The supplied vowel controls and shared observations suffice to identify a dictionary. Alternative observers disagree about which edits worked. The pilot cannot establish intelligible lyrics or self-discovered phonemes.

**Clues toward a solution** — A pitch match survives even the loss of all vowel evidence. Require separate evidence about the vowel and consonant transition.

**Likely unlock** — Use independent, blinded labels on sustained vowels and transitions from multiple singers. Hold out entire singers and sessions. Replace the supplied coordinates only after a learned representation predicts those interventions.
