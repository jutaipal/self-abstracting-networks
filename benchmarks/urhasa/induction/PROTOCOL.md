# Learning the primitive tables • 1 January 2027

> OK, but can you use urH-ASA to derive the mathematical primitives themselves from the data, without supplying them? Can it then learn absolute counting and generalise to unseen counts and reversed instructions? Commit to SAN.

OpenAI Codex, GPT-6, reasoning setting unavailable. Continuation of
urHASA-quantity-operation at 63716e4e7a1d9127b31464d8fc4a7356302cbc1a.
Freeze before fitting. Distinguish a finite, structured hypothesis class
from assumption-free inference. Supply no arithmetic evaluator to the
symbolic learner. Give both solvers the same raw string pairs.

## Observation and shift

Generate a fresh opaque vocabulary in each of six paired seeds 91031–91036.
Three payload tokens, six comparison tokens and two absolute queries.
Give answers as strings including opaque positional numerals with digit
order and symbols hidden. Train on counts 0–6 and comparison questions
A,B,C,D,EA,FD, plus singleton number queries U,V. A,C ask for the more
common token, B,D the less. U,V ask for the absolute multiplicity of
each token. A prefix E or F exchanges roles. Present every training list
under all eight questions. Include empty and one-token extension pairs,
identity-exchanged lists and random layouts at length 20. Only the
generator and scorer have the dictionary. Comparisons alone give no
target for naming a number. Test this separately.

Hide EB, FC, EEA, FFD and all numerical compounds including EU, FV.
Use familiar counts on held-out layouts, new counts 7–10 at length 20,
the same range at 36 and 11–17 at 36. Check disjoint raw sequences,
exchange/reversal orbits and length with unordered count pairs across
train, validation and test. Preserve dependence within each list and
across exchanges. Validation selects the transformer epoch. Hold all test
strings back until every fit is frozen. Audit longer carry chains on the
learned rules only. Repeat symbolic induction from scratch on anonymous
ternary strings with counts 0–8, testing 9 and higher.

## Priors and controls

Search for a crossing, word-valued response channels and reusable
finite-state local rewrites under appending a token. Infer scan direction,
state transitions, symbol outputs, terminal strings and a categorical
readout from aligned streams. Use urH-ASA to translate instructions to
empirically witnessed edits. Retain ambiguity across equally small exact
programs. No provided addition, successor, count, signed reducer, order
test, digit values, radix, particular permutation, or reversal table.
Disclose all structural priors. Compare a standard small transformer with
an autoregressive answer channel (two layers, four heads, width 32, FF 64,
20 epochs, AdamW, batch 96), empirical transition lookup without extrapolation
and a supplied-grammar task check. Use a bundle shuffle preserving the
paired lists. Include a comparison-only ablation, an ambiguity witness
and a test omitting the role bridge for numerical questions.

Primary outcome is exact **four-word** success on U, V, EU and FV
simultaneously for each non-tied list with both counts 7–10 at length
20. Ties cannot distinguish a swap. Compare to the transformer by
two-sided paired sign randomisation over six seeds. Secondary outcomes
include exact word accuracy, novel comparison pairs, double reversals,
confidence, abstentions, high-digit transfer, null behaviour and
sensitivity to evidence. Archive raw outputs and a same-seed replay.
These seeds replicate one grammar, not a population of tasks.
