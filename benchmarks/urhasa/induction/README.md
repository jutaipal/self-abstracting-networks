# Can a learner discover the arithmetic of counting?

**In this synthetic language the learner recovered an executable counting rule.** Given anonymous strings for counts 0–6, it induced a two-state digit rewrite and comparison tables. The existing urH-ASA writer transferred a role exchange learned from comparative questions to numerical questions. Across six recodings the program got all four answers right on 288/288 unseen non-tied lists at length 20. The small transformer got 0/288. It was also weak within the training range, so the experiment cannot isolate an architectural impossibility.

[Brief](output/pdf/Discovering_counting.pdf) · [Protocol](PROTOCOL.md) · [Acquisition notes](ACQUISITION.md) · [Induction code](../../../san/hasa/urhasa/induction.py) · [Full scores](results/summary.json) · [Local checks](results/certificates.json) · [Hashes](results/SHA256SUMS)

1 January 2027 · GPT-6 / OpenAI Codex, reasoning setting unavailable · SAN **urHASA-quantity-operation**, H-ASA 0.5.0 and SAN contract 0.1. Parent [quantity pilot](https://github.com/jutaipal/self-abstracting-networks/tree/63716e4e7a1d9127b31464d8fc4a7356302cbc1a/benchmarks/urhasa/quantity) · [protocol](https://github.com/jutaipal/self-abstracting-networks/commit/8ae437fc6480c249416528c3906f8d5676de72b9) · [frozen fits](https://github.com/jutaipal/self-abstracting-networks/commit/233ee066cd36f5f53c109c189b6f7293e4ca5291) · [scoring lock](https://github.com/jutaipal/self-abstracting-networks/commit/567cc2503498cd63605a7cbb11f0849ea4ac146e) · [raw evidence](https://github.com/jutaipal/self-abstracting-networks/commit/613b943f831a42b28da397f8d7db6ed1db026ab1). Added an opt-in module. The existing engines, defaults and main are unchanged.

## What was supplied, and what was learned?

The [earlier solver](../quantity/README.md) explicitly tried a sum with signed weights. Here no solver-side operation list includes counting, arithmetic, magnitude order, a known radix or an exchange table. The new front end induces transition tables before the existing writer is called. It uses symbol equality, finite enumeration, string slicing, concatenation, scans and agreement checks. The structural prior is substantial.

| Supplied | Inferred from training |
|---|---|
| Flat token strings and exact answer strings, including count examples | Token roles, which questions expose variable-length responses, initial strings |
| A complete crossing with a prefix alphabet, empty list, exchange twins and one-symbol extensions | The association between a symbol and a changing answer channel |
| Independent response channels updated by a stationary finite-state transducer, one output per input glyph plus terminal string | Scan direction, state count, every output glyph and transition, when to propagate and stop carry |
| Synchronous categorical readout with padding and the smallest possible number of states | Padding side, filling glyph, traversal order, initial state and full comparator |
| A prefix acts consistently across tasks via a relabelling of the input alphabet | Which relabelling realises each action, whether composition cancels, application to new strings |

Only [world.py](world.py) and the independent scorers know numerical meanings. The symbols of the input and output alphabets are shuffled in each seed. Half of the words are written least significant glyph first across seeds. Numeral notation itself is structured information. The experiment does not infer the concept of number without numerical observations, invent its own notation, or start from a blank computational language.

### How the recovery works

1. Enumerate compatible prefix partitions. Require identical sets of list suffixes for all questions, including the empty list. A variable-length singleton answer provides a register. An observed edge from list x to list xt gives an input/output pair for the action of t on that register. No count IDs, pairing IDs or arithmetic teacher are passed in.
2. Enumerate complete deterministic transducers, starting with one state and stopping at the smallest supported size (cap three states and three glyphs). Try both scan directions. Every transition and terminal must be witnessed. Identity fits two syntactically different orientations which agree. For each relevant symbol a single two-state machine survives. A separate regression test uses the same search for a prefix parity transformation.
3. For categorical responses, group lists by equality of their response profiles. Choose an injective singleton as the reference coordinate. Fit a scan over aligned register strings. The minimum number of states is bounded below by the number of distinct outputs. Search exactly at this bound, branching on unobserved intermediate states. Two binary rules fit, one in either direction. They agree at all widths.
4. Derive local question transformations from the answers to observed suffixes and their prefixed forms. Enumerate all payload relabellings. Only edits witnessed on every training list qualify. Pass the two induced table languages to `UrHASA.discover`. Two unanchored correspondences survive and agree on the relevant actions. For a new instruction, translate its nested expression and execute the resulting edit on the list before computing the answer. Abstain on disagreement. The base reference coordinate can have either orientation.

### Why it can exceed the training range

After freezing, [verify.py](verify.py) interprets the discovered transitions using the private codebook. In radix b, the active state sends digit d to the remainder of d + 1 modulo b. It stays active on the largest digit alone. The inactive state copies, and only the active state emits a terminal 1. Irrelevant input symbols leave the register unchanged. These statements were checked for every digit, state, channel and recoding. They are properties of the resulting tables.

Write c for the incoming state credit, either 0 or 1. Each cell satisfies **d′ + b c′ = d + c**. At the end the terminal word has value c. Induction on word width gives output value equal to input value plus initial credit. Starting from the single zero glyph, a second induction on list length gives the exact number of matching symbols. The emitted representation remains canonical since a leading maximum that wraps is followed by a terminal 1. Relabelling the two symbols exchanges these counts. Applying that edit twice is the identity.

The two surviving binary comparators use the first unequal digit from the most significant end or the last unequal digit from the least significant end. Both implement the same ordering after zero padding. This is a conditional statement about the recovered rules at arbitrary finite widths, with sufficient time and memory. Only a finite subset was executed. It does not prove that every compatible program extrapolates.

## Experimental design and scoreboard

A and C ask for the more common item, B and D for the less common. A tie has its own token. U and V request the counts of X and Y. E and F exchange the two roles. Training questions are U, V, A, B, C, D, EA, FD. Neither reversal prefix was ever applied to a count question in training. Held out are EU, FV, EB, FC, EEA, FFD, EEU and FFV. For each seed use 153 training lists (1,224 questions), 55 validation lists (440 questions), then the four panels below. Validation selects only the transformer checkpoint.

Both methods see identical training strings. The tests exclude shared full sequences, list orbits under reversal and exchange, and profiles of length plus unordered counts across splits. The 7–10 panels intentionally share count pairs at different lengths. Validation and layout reuse familiar values. Filler distribution and output width also shift. Seeds 91031–91036 vary codebooks, layouts and neural initialisation. Related prompts are repeated measurements on one synthetic grammar.

| Counts and list length | Lists per seed | Writer exact, all questions | Transformer direct counts | Transformer reversed counts | All four correct, writer | All four correct, transformer |
|---|---:|---:|---:|---:|---:|---:|
| 0–6 at 19 | 55 | 100% | 44.39% | 16.82% | 252/252 | 0/252 |
| 7–10 at 20 | 80 | 100% | 2.29% | 0.31% | 288/288 | 0/288 |
| 7–10 at 36 | 80 | 100% | 0% | 0% | 288/288 | 0/288 |
| 11–17 at 36 | 224 | 100% | 0.07% | 0% | 1,008/1,008 | 0/1,008 |

Primary requires all of U, V, EU and FV correct on each non-tie at 7–10 and length 20. Each seed scored 48/48 versus 0/48. The exact two-sided sign randomisation over paired seeds is **2/64 = 0.03125** under exchangeability. This is the minimum attainable here. Single-word percentages include ties. The transformer got 22/960 direct words and 3/960 reversed words right in this panel. It answered 57.78% of the familiar comparison questions, 25.73% of withheld EB/FC, and both directions correctly on 4.51% of non-tied comparison pairs. The writer got all 42,144 binary panel answers right.

A separate stress test passed 66/66 questions per seed at 11 chosen sizes, including X repeated 4,096 times followed by Y repeated 4,095 times. Ternary passed 60/60 per seed at ten sizes up to 2,187 after the first acquisition. These carry probes are narrow. They do not substitute for adversarial tests.

| Transformer shift | All words correct | Gap one | Ties | NLL per word | Brier, correctness | ECE | Wrong with confidence ≥0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Layout |44.89%|43.23%|44.95%|2.507|0.297|0.231|6.65%|
| New 20 |28.22%|19.10%|35.58%|3.056|0.227|0.216|0.13%|
| New 36 |22.53%|20.83%|22.36%|4.331|0.263|0.275|0.33%|
| Far 36 |21.81%|19.49%|21.76%|5.097|0.231|0.233|0.16%|

Greedy decoding receives no answer length. Exact agreement requires the entire word and end marker. The 12-step safety cutoff counts unterminated outputs as misses (44 on the far panel). Confidence multiplies probabilities along the greedy path. NLL uses the true word under teacher forcing, including termination. ECE uses ten equal-width bins. Calibration is meaningful only for the probabilistic baseline. Deterministic rules report exact errors and abstentions.

The baseline is a 17,894-parameter causal transformer with separate input and response tokens, two independent blocks, four heads, width 32, feed-forward 64, GELU, sinusoidal positions and zero dropout. AdamW, weight decay 0.01, peak LR 0.003 after two warmup epochs, cosine to 5%, clip 1, batches of 96, 20 epochs. Minimum validation answer-token NLL selects the epoch. Mean single-thread fitting times on this host were 18.28 s for the network and 0.07 s for symbolic binary fitting. Peak process RSS was about 300 and 40 MiB respectively. These numbers include library overhead. The search is exponential in table size. The network was underfit and has no built-in recurrent digit rule. This is not a claim about trained large language models.

## Falsification and active identification

- **Comparison only.** The learner finds no variable-length channel. More generally every strictly increasing recoding applied to both quantities preserves every comparison. Without numerical grounding the name of a quantity is unidentifiable. A rule that saturates above six can also fit the finite numerical training set if one enlarges the hypothesis class.
- **Transfer assumption.** A counterworld ignores reversals on number requests alone. It preserves all training responses and makes the same frozen program score 0/288 on the primary endpoint. Treating the prefix as one shared operation is a prior. The exact writer is one way of applying this prior. A simpler model that assumes the same relabelling could tie it.
- **Ablations.** Direct categorical composition with learned registers gets base counts and all comparisons right but abstains on unseen numerical prefixes, for 75% overall coverage. Lookup of observed register transitions succeeds on familiar values but cannot leave the observed range. With only length-20 training lists the induction procedure lacks empty and adjacent anchors and abstains. The supplied grammar oracle validates every target. Whole-bundle label shuffles within equal-size identity-exchange orbits retain paired answers and fail to produce a consistent chart in all 12 fits. These few null fits are a pipeline check.
- **Ternary failure.** Every initial fit through 8 abstained. Two-digit canonical words lack an internal zero to copy after carry stops. Allowing one unwitnessed transition gave six completions. They all predict the same word for 9, and six different words for 10. The minimax experiment selector chose 10 among repeated-symbol probes through 16. We purchased its immediate predecessor as well for adjacent observations. This cost four lists, 32 answers, including both orientations. A matched addition of four new layouts at counts 7 and 8 failed. We diagnosed the gap before running this selector. The acquisition analysis is exploratory.
- **A deceptive perfect test.** After acquisition all 1,008 non-tied far-panel sets passed, yet ten comparators survived, only two correct for arbitrary widths. A second minimax search picked 10 versus 9 and its exchange. At the same total length, the control used 18 versus 1 and its exchange. Each costs two lists and 16 answers. In a fresh 18–26 challenge the original and control models answered 168 of 180 reversed comparisons per seed and abstained on 12. The selected query reduced ten alternatives to two equivalent ones and answered all 180. Even excluding 18, which appeared in the control, performance was 140/144 versus 144/144. The outcome concerns informative measurement selection within this finite catalogue.

## Reproduce and audit

Python 3.12.16, NumPy 2.3.5, PyTorch 2.7.1+cpu and SAN dependencies. PDF requires ReportLab 4.4.10 and Liberation Sans. From the repository root, first verify the saved files. Run replay on a clean disposable checkout as it rewrites numerical files, times and hashes.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd benchmarks/urhasa/induction
nohup sha256sum -c results/SHA256SUMS > integrity.log 2>&1
nohup python -m unittest -v test_induction.py > tests.log 2>&1
nohup bash replay.sh > replay.log 2>&1
nohup python brief.py > brief.log 2>&1
```

The first seeded checkpoint and every curve entry replayed identically (state hash `32066f7f096230ae3748bc9b9cb2e602cd18c4d8a9d415d3a031622644f28582`). Causal masking was tested by changing future labels and removing them altogether. The same rewrite engine recovered a prefix parity transformation on unseen width-eight strings. Regression tests also cover a further recoding, row reversal, extra instructions, checksum loading, split audits and raw score recomputation.

All files are in [results](results). For each seed, NPZ stores the selected network state and fit JSON stores learning curves, resources and hashes. Files with suffix `_rules.json` give all inferred edits, rewrites, local examples, readouts, correspondences, terminal strings and failed fits by radix. The `_raw.json.gz` files give every target, prediction, gap and neural confidence in list-major ASK order, followed by the stress probes. Rebuild inputs with `world.dataset`. Metrics files include per-question results, measured seconds and coding keys. The `_challenge.json` files archive both new observations, rules and individual scored lists. The oracle and audit routines are external to induction.

## Frontier, negative results and future directions

The [finite writer](../discovery/README.md), [incomplete evidence](../noise/README.md) and [earlier quantity task](../quantity/README.md) are related SAN experiments. The [reasoning_helper contrast assay](https://github.com/jutaipal/reasoning_helper/tree/f916a34791f4a63e34fc4b22fa6e44b5e4b5725c/experiments/contrast_readouts) motivated the reversal question. It supplied no training labels. This study does not test biological circuits or PWM500 transfer.

| Goal and status | Where inference stops | Evidence | Replacement trigger and likely unlock |
|---|---|---|---|
| DISPROVEN here • extrapolate by lookup | First unseen transition | Zero coverage on new20 | Require a reusable rule on unseen width |
| DISPROVEN here • a high far-panel score resolves the law | Ternary comparator | Ten tied readouts, eight fail cell checks | Seek maximal disagreements before accepting the law |
| DEFERRED • learning without charts | Exact response channels | Fixed-length-only examples fail | Learn hidden string states on sparsely overlapping observations and evaluate abstention |
| DEFERRED • strong neural comparison | Within-range fit | Only 44.4% exact base words on familiar layouts | Compare against a length-general recurrent learner matched on in-range accuracy |

1. **Existing data, assumed utility.** Lock the learned edit and probe unseen paraphrases in the reasoning_helper assay. Require paired gains over matched label controls.
2. **Active acquisition, experimentally demonstrated here.** Compare minimax versus random probes at the same cost on fresh blinded radices. Avoid spending the budget on observations where every survivor already agrees.
3. **Exploration, assumed utility.** Try non-positional and irregular numeral systems with a small transducer budget. Count abstentions and retained errors under label noise before expanding the grammar.
4. **Open theory.** Derive the minimal experiment set separating observationally equivalent charts from distinguishable ones. Reject claims of uniqueness whenever two surviving programs disagree on any admissible query.
