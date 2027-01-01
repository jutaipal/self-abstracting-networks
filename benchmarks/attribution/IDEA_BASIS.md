# How many ideas does it take to reconstruct SAN?

**SC reproduced the capability lists for 15 research directions from 61 broad combinations of ideas. With the distinguishing technical details retained, it needed 88.** There are multiple equally small sets. In the detailed case 84 combinations are forced and four permit substitutions. The smallest dictionary is conditional on the supplied vocabulary, the evidence links and the operations allowed. This study cannot regenerate the SAN source tree or infer authorship from a program.

[Three-page brief](SAN_idea_basis.pdf) · [All generators, options, contributors and evidence](IDEA_MAP.md) · [Scientific coding](idea_features.tsv) · [Results](idea_results.json) · [Independent checks](idea_checks.json) · [Prompt](https://github.com/jutaipal/self-abstracting-networks/blob/87eea94cc4015d8d0a54e0ebbd1b69f8a7e07513/prompts/2027-01-01-san-minimum-idea-basis.md)

## What the minimum contains

The original goal, as described by Jussi Taipale, was to combine prior biophysical knowledge with end-to-end learning. ASA was his proposed method. The later music and mathematics work gave the resulting tools a more general interpretation. The [earlier chronological study](PREAMBLE.md) separates those events.

| Examples required in the detailed solution | Evidence of contribution |
|---|---|
| Reusable priors, graph revision and selection by description length | Taipale proposed these directions. ChatGPT supplied the local pilot, frozen probes, Hasse representations and wake–sleep programs. |
| Reachability and independent falsification | Taipale asked about learning paths. ChatGPT built the sign trap and global certificate. Claude designed the staircase test and challenged the proposed accuracy comparison. |
| Generator repair, experimental choice and critic renewal | Taipale specified these operations. Gemini implemented the initial ASA in Antigravity. ChatGPT drafted the recursive brief. An Antigravity session implemented the extension. |
| Directing, verification and reversible removal | Taipale proposed the external hierarchy and sequential screening. The ChatGPT review credited as Astra specified the director and matched controls. Gemini formalised the directing condition. A separate Astra review and Antigravity implementation addressed dormant features. |
| Musical nesting and local versus global tests | Taipale specified the base-preserving combination and classifier comparison. The Astra-labelled mission and the Antigravity transfer linked music back to model evaluation. |
| Translation, grounding and equivalent forms | Taipale asked for the self-revising translator, common language and an experiment identifying anonymous actions. Codex supplied writers, algebraic analysis, tests and a cost comparison. |

The table is a guide to the source records. An implementation, question and proof can be separate contributions. For example, the loss gap 61/80 requires mathematics absent from the initial question. The detailed vocabulary distinguishes the square certificate, while broad coding can collapse question and proof. A tie in [the basis map](IDEA_MAP.md) grants no priority over the other entry.

## What was reconstructed

The starting point is the [frozen audit](https://github.com/jutaipal/self-abstracting-networks/tree/64472256eb0f46cc5721f37b369b3b6187ebce35/benchmarks/attribution), with 142 documented acts and 19 outputs. I used the same 15 scientific outputs as the preceding analysis. Programme history, the preamble, the user guide and the separate review are excluded as output groups. Records in those groups still enter if they also occur in one of the 15. The 19-group sensitivity study includes the separately coded numerical reviews.

I assigned short descriptions of actions and technical qualifiers to individual claims, before computing the credit shares. The [mapping](idea_features.tsv) is a researcher judgement made with knowledge of the ledger. The numerical solver gets feature sets and membership, with no actor names in selection. It did not discover the meaning of the claims from raw English. This distinction matters for rare qualifiers. A different reader may split a mechanism in two or conflate two distinct mechanisms. Empty rows have no separate operation in this coding. Of the 142 acts, 117 carry operations in the 15 groups.

Each nonempty coded record supplies a set of actions. Identical sets form one candidate. A candidate can be used in exactly those outputs with a matching source record. Its contribution is the rectangle consisting of its features crossed with those outputs. SC combines the chosen rectangles by positive set union. It cannot delete an inconvenient feature, import an idea into an unrelated group or invent a new observation. The reconstruction target is the **union of observed operations in each group**. The order, numerical estimates, proof terms, dependencies within a record and the names of the contributors are separate information.

| Quantity | Broad | With technical qualifiers |
|---|---:|---:|
| Feature vocabulary | 36 | 151 |
| Distinct observed combinations | 101 | 114 |
| Positive action–group cells | 213 | 427 |
| Cells from the five 20 December entries alone | 32 | 61 |
| Minimum with original destinations | **61** | **88** |
| Required in every minimum | 50 | 84 |
| Equal-size solutions | 9,216 | 16 |
| Shortest solutions under the subset code | 2 | 4 |
| Minimum if the same combination can be used anywhere it fits | 38 | 88 |
| Minimum to recover each of the 117 records separately from observed combinations | 86 | 113 |
| Minimum to recover each record if arbitrary fragments may be extracted | 36 | 112 |

The last two lines change the target from groups to individual records. Under arbitrary fragment extraction, 36 is the entire broad action vocabulary. The data give no evidence for fewer positive primitives at that resolution. At detailed resolution, even free fragmentation saves only one generator relative to using the observed combinations for individual records. Counting fewer headline topics would discard substantial distinctions.

### Why the minimum is exact

For each required cell, list every candidate that supplies it. A singleton list forces one candidate. After selecting forced entries, split the remaining incidence graph into disconnected components. The [native urH-ASA writer](../../san/hasa/urhasa/writer.py) searches each component by expression size. Its terminals are the observed candidate masks, its binary operation is union and its target is the set of required cells. A tree with k leaves costs 2k−1 operations including its terminals. The search only needs closed terms, hence no free variables. Limits are 100,000 attempted applications per component and at most eight leaves. No budget was exhausted. In the broad case there were eight residual searches, in the detailed case four. The rest of the selections followed from forced evidence.

For an independent lower bound, remove every provider list that contains a smaller list. On these data the remaining lists are pairwise disjoint. Each requires at least one selection, and one choice per list suffices because every original list contains a retained one. The witness cells are stored in `positive.certificate`. The writer attains that bound. Multiplying the list sizes gives the exact count of minimum models. Because all coding costs used for the dictionary are positive and additive, taking the least costly entry in each list also minimises bits in this family. This convenient disjointness is checked on these data. It need not hold in another repository.

For the record-level question the writer separately attempts each observed set from its strict subsets. If their union misses any element, the set is necessary. Otherwise it is generated from smaller sets by induction on size. Alternative languages use exact binary covering and packing programs, with equality checked on the resulting integer witnesses. For unrestricted fragments, every positive factor can be enlarged to the intersection of the rows in which it is used. Enumerating those intersections is sufficient.

### SC replay and residual cost

The two standalone streams [broad](ideas_broad.bin) and [detailed](ideas_detailed.bin) store the vocabulary, output names, learned merge program, masks and destinations. [The decoder](idea_codec.py) imports native SC and urH-ASA. It does not read the ledger, feature table, target lists or credits. It feeds each selected entry to SC as a structural concept, reads the actual injection instructions and applies the learned Boolean merge to the emitted action labels. The urH-ASA writer learns union as XOR plus the overlap correction on the complete two-element truth table. SC’s style vector carries no provenance. All 15 outputs at both resolutions matched exactly. This tests the adapter under its explicit interpretation of SC rules.

The source ledger still occupies **43,909 bytes** compressed with zlib level 9. The annotation table takes a further **2,675 bytes** in the same format. These are measured literal side channels if retaining the complete evidence and reading, charged separately from the summaries. They are not estimates of the minimum residual. Neither the 847-byte broad plan nor the 2,913-byte detailed plan contains those records. No source code, weights, original transcripts or experimental results are inferred from those bytes.

## How much each contributor supplied

My primary estimate asks how many bits each contributor adds to the **capability table itself**. It avoids choosing one winning decomposition when alternatives exist. For each of 512 subsets of the nine labels, form the table supplied by that subset. Keep the vocabulary and group order fixed. Encode it using the shortest of five fully decodable codes, paying three selector bits. For contributor i, average the increase in that length when i joins the preceding contributors across all orders. This is the Shapley value of the description length game. The calculation enumerates subsets exactly using weight 1 / (9 × C(8, k)) for a subset of k others.

| Ledger label | Detailed bits | Detailed share | Broad share | Detailed, tighter links | Detailed dictionary share |
|---|---:|---:|---:|---:|---:|
| Jussi Taipale | 645.7 | 40.6% | 41.5% | 42.1% | 34.7% |
| Antigravity Agent | 247.1 | 15.5% | 16.9% | 15.1% | 13.7% |
| OpenAI Codex | 180.1 | 11.3% | 11.1% | 14.2% | 15.7% |
| Gemini | 170.0 | 10.7% | 10.1% | 12.4% | 11.8% |
| Historical ChatGPT | 160.7 | 10.1% | 8.4% | 11.1% | 15.4% |
| Astra-labelled advice | 135.5 | 8.5% | 8.1% | 1.4% | 4.4% |
| Claude | 22.0 | 1.4% | 1.9% | 1.1% | 1.9% |
| Relayed API review | 15.7 | 1.0% | 1.2% | 1.5% | 1.4% |
| Family feedback | 14.3 | 0.9% | 0.9% | 1.1% | 1.1% |

The detailed column allocates 1,591 bits above the empty table. Rounding can alter totals. Antigravity Agent is a Git identity. Its underlying model is often unresolved. Astra denotes advice as labelled in its source. The separately matched H-ASA review is counted once under historical ChatGPT. There is no basis for converting these labels into provider totals. The separate Claude review includes work outside the selected outputs. Including all 19 groups raises Claude’s detailed share to 3.5% and Taipale’s to 41.3%.

The tighter analysis drops the seven weak link kinds from the preceding study. Its 99 active records need 59 broad or 77 detailed combinations. The fall in Astra’s share is large because one relayed music mission connects to many later records through contextual links. **The estimate for Taipale is relatively stable across table codes and link choices. Individual agent estimates can be fragile.** No interpretation as labour, priority, novelty, causal necessity or economic value follows.

### What the codes charge

The five table codes are a dense bitmap, a single enumerated subset of the full grid, one subset per output, one subset per feature and a dictionary of repeated column patterns plus their indices. A subset of k out of n costs an Elias gamma code for k+1 and the ceiling of log₂ C(n,k) bits for its colexicographic rank. The repeated-column code pays for its entry count, each nonzero pattern and every index including zeros. The direct optimum was 536 bits for broad and 1,595 for detailed, including the selector. The empty table costs four. The detailed winner was the per-output subset code. Every one of the 1,024 coalition streams across the two main resolutions was independently decoded. The broad game has eight negative single-coalition marginal changes because adding content can make an existing pattern cheaper. The detailed game had none. All final shares are positive.

An alternative question concerns **ownership of description costs in the smallest documented dictionary**. Here, each nonempty action set and its destinations are sent as gamma(k) plus the rank. The alternatives are an explicit index list and a dense mask. Within the best additive code, distribute each entry’s cost evenly across its observed destinations and each destination's share evenly among its distinct providers. Average over tied optima. This is a weighted coverage allocation for a fixed choice of generators. Vocabulary, decoder and grid dimensions are common overhead. Prioritising commissioning versus delivery where both appear changes Taipale’s detailed dictionary share from 33.4% to 36.0%. The broad dictionary gives 50.8% under equal-provider allocation. These are different estimands from the Shapley decomposition of the entire table.

| Conditional payload | Broad bits | Detailed bits |
|---|---:|---:|
| Smallest documented dictionary, subset code | 1,378 | 3,251 |
| Same search with explicit lists | 1,722 | 4,050 |
| Same search with dense masks | 3,111 | 14,608 |
| Literal output bitmap | 540 | 2,265 |
| Shortest table code including selector | 536 | 1,595 |

**Negative result.** Explicit provenance-constrained dictionaries cost more than storing the small output table directly. Their value here is interpretability. The standalone streams also pay 5,395 and 20,048 header bits respectively including the dictionary count, string vocabulary, routing names, merge rule and mode. Full unpadded totals are 6,773 and 23,299 bits. Python, SC, the writer and the codec are the common decoding machine. No claim of language-independent description length is made.

## Falsification and generalisation

- **Shuffles.** Randomly permute intact signatures among records of the same feature count, moving the entire record once across all its groups. This preserves the multiset of signatures, action counts per record and shared membership structure. Over 96 permutations per resolution the minimum averaged 77.76 (68–88) and 110.69 (107–113), respectively. None was as small as observed. The association could reflect shared prompts, the coding procedure or repeated specifications and implementations. The shuffle does not establish independent scientific discovery. Seeds 271828, 314159 and 161803 each give 32 draws.
- **Transfer ceiling.** For each held-out output allow any pattern observed in another output, provided it fits the known answer. Even with this oracle, other groups cover only 198/213 broad and 293/427 detailed cells. Entire profiles are recoverable for eight broad outputs and only two detailed ones, inference and duality. Some records appear in more than one group. This is an optimistic overlap bound with access to the answer, not a prediction test.
- **Identity control.** Swapping JT and Gemini labels leaves all table bits unchanged and swaps their allocated values. Names come from documented evidence. The solver cannot authenticate them.
- **Boundary.** Selecting a minimal representation of the coded research directions is feasible. Recovering the history or trained models from those summaries is underdetermined. The minimum would change under a different vocabulary, negation, interaction rules or a different output inventory.

## Reproduction

[Raw numerical results](idea_results.json) · [Second pass and tighter links](idea_checks.json) · [Solver](idea_basis.py) · [Standalone codec](idea_codec.py) · [Credit codes](idea_credit.py) · [Independent checks](validate_ideas.py) · [Ledger history](RECOVERY.md)

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, ReportLab 4.4.10. Native SAN code is pinned to the input revision. No modifications to the shared API. No model calls or training. Run from the repository root. The standard replay compares bytes to stored results. The optional `--cache` input is a directory of original Git files named by source key as in the prior audit. All 127 files and 336 spans were checked. A separate replay with Python hash seed 917 reproduced both streams and results.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup python3 benchmarks/attribution/idea_basis.py > ideas.log 2>&1
nohup python3 benchmarks/attribution/validate_ideas.py > idea-checks.log 2>&1
nohup python3 benchmarks/attribution/idea_codec.py benchmarks/attribution/ideas_detailed.bin > decoded.json
nohup python3 benchmarks/attribution/idea_map.py > map.log 2>&1
nohup python3 benchmarks/attribution/idea_brief.py > brief.log 2>&1
```

The numerical report has SHA-256 `e117fd6af13d7b988c94c62b2ac85e96d0d138195caaae4af03d6489c7444695`. See `positive.certificate` for the lower bound, `positive.search` for writer expressions, `candidates` for provider roles, `strict` for per-act composition, `codecs` for alternatives and `table_mdl` for all coalition lengths.

## What would discriminate between interpretations?

1. Have a second reader independently code the original claims with names hidden. Re-estimate the bounds before looking at actor identities. Discard any precise ranking that changes with plausible coding.
2. Seek original design replies behind the music mission, Layer Cake, API review and director. Independent responses would improve attribution more than another copy of a prompt. Retain a separate entry for every decision that the response actually added.
3. Freeze a train-only vocabulary, withhold entire source threads including quoted derivatives, and ask SC to build executable candidates from the remaining ideas. Require accurate prediction on independent tests before calling that reconstruction of behaviour.
4. Compare matched, fixed-budget rediscovery sessions with and without one hint. A low bit share could still have large causal value if a short intervention redirects the entire search. The current ledger cannot resolve that question.

OpenAI Codex (GPT-6), 1 January 2027. This analysis uses SAN’s native SC and urH-ASA, classical set cover, enumerative coding and Shapley allocation. [Original research inputs](INDEX.md).
