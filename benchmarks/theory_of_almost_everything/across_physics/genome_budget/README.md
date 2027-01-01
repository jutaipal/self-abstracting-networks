# Counting from DNA towards a theory of biology

1 January 2027 · [Earlier comparison of laws and inputs](../nested_fields/README.md) · [Inputs](inputs.tsv) · [Full inventory](scale.tsv) · [Finite proofs](Capacity.lean)

**The genome is a message to an already operating system.** Start with the length of that message. A decoder shared by millions of organisms can be expensive, yet cheap per organism. When a decoder is unknown, the length of a single message cannot tell us how long the decoder takes to describe.

## Three ways to count

Use one ordered string over four possibilities per position. With known lengths, two bits per base pair suffice. A complementary strand carries no second independent choice in this representation. All byte units here are decimal. This accounting excludes sample identity, chromosome boundaries, ambiguous symbols, sequencing quality, molecular modifications and the state of the cell.

| Object | Literal sequence bits | Packed size |
|---|---:|---:|
| One T2T-CHM13 nuclear reference, autosomes and X | 6,109,630,944 | 763.70 MB |
| Two nuclear sets at that same length | 12,219,261,888 | 1.527 GB |
| One reference per eukaryote, assembly mean scenario | $1.862\times10^{16}$ | 2.327 PB |
| Same species counts, matched size estimates | $2.107\times10^{16}$ | 2.633 PB |
| Same counts, broader genome-size means | $6.863\times10^{16}$ | 8.579 PB |
| All physical DNA copies, biomass-based central figure | $1.06\times10^{38}$ | $1.325\times10^{37}$ bytes |

[Nurk et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9186530/) report 3,054,815,472 nuclear base pairs in this assembly plus 16,569 mitochondrial bases. The diploid row simply doubles the nuclear length to illustrate the scale. Actual individuals differ. [Landenmark, Forgan and Cockell](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002168) estimated $(5.3\pm3.6)\times10^{31}$ megabase pairs of physical DNA. Converting to bits multiplies by two million. That inventory counts enormous numbers of related and repeated copies. It is unsuitable as an estimate of independent genetic instructions.

### What does one more genome cost?

In the published [AGC comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC9994791/), 94 human haplotype assemblies plus two references occupied 293.2 GB in the original files and 1.45 GB together under compression. The original files used a different representation from the two-bit baseline. The **marginal** size for an additional haplotype was about 20–25 MB in their single-reference setting and 5–8 MB with blocks of 50, roughly 40–64 million additional bits in the latter case. This is a literature result, not a new compression run. It prices representation, within-human variation and assembly differences in a specific collection. It tells us neither the clinical importance of a difference nor the savings across species.

### How much DNA would cover the species on Earth?

For one representative per species compute $B=2\sum_g N_g\bar L_g$ bits. Use [Mora et al., Table 2](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1001127) for group counts and [the 2015 genome-size survey, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4571570/) for three sets of mean lengths.

| Group | Species scenario | Mean assembled Mbp | Packed TB |
|---|---:|---:|---:|
| Animals | 7,770,000 | 1,153.98 | 2,241.61 |
| Plants | 298,000 | 1,065.82 | 79.40 |
| Fungi | 611,000 | 34.98 | 5.34 |
| Other protists | 63,900 | 61.11 | 0.98 |

The total of the rounded counts is 8,742,900. The final group combines 36,400 protozoa and 27,500 chromists. We approximate plants by the survey's land plants. For the broader comparison use the matched protist estimate because the database average was unavailable. The assembled samples included only 149 animals, 83 land plants, 218 fungi and 70 protists. Animals account for about 96% of the first calculation. An animal mean poorly matched to the diversity of insects alone could substantially change the result. The three totals are sensitivity scenarios, not uncertainty intervals. See [Wiens on alternative richness projections](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002388).

For bacteria and archaea, use a round 3 Mbp per unit to expose sensitivity. [A comparative survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC11804679/) reported medians of 2.19 Mbp for archaea and 3.88 Mbp for bacteria. The following units do not all correspond to the same species definition.

| Additional units | Extra packed storage |
|---:|---:|
| 2.2–4.3 million | 1.65–3.23 TB |
| 100 million | 75 TB |
| 1 billion | 0.75 PB |
| 1 trillion | 750 PB |

The first row uses [Louca et al.'s full-length marker clusters](https://pmc.ncbi.nlm.nih.gov/articles/PMC6361415/). The last is a sensitivity test inspired by the [Locey–Lennon microbial scaling extrapolation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4889364/). Applying that extreme to additional prokaryotes is hypothetical. It is not a census, and a general microbial estimate may overlap eukaryotes. At this length assumption, about 3.1 billion additional units equal the assembly-based eukaryotic total. No global point estimate follows. Viruses, within-species diversity, extra organellar sequences and extinct lineages are outside the representative catalogue calculation.

## The reverse bound

For an input $G$ of $n$ positions, with the environment, starting state and decoder $F$ already specified, transmitting $G$ is sufficient to predict every output of $F(G)$, however long its trajectory. If that prediction meets the tolerance, the extra message can use at most $2n$ bits given the length. If the whole ordered catalogue is already shared, a **24-bit index** selects one of 8,742,900 listed representatives. The catalogue and any individual differences still cost information.

If the receiver needs the decoder as well, charge its description. For a chosen two-part message and common side information $C$,

$$L_e(Y\mid C)\le L(F\mid C)+L(G\mid F,C)+L_e(\mathrm{corrections}\mid F,G,C)$$

provided that the parts are decodable, the corrections suffice, and all framing is included. A complete self may require history, development, unobserved state and chance. This inequality gives a candidate upper bound, not a claim that supplying a genome alone reconstructs a life.

**Why the size of the message cannot price a theory.** Even if we ask for only one binary outcome, $4^n$ possible inputs admit $2^{4^n}$ unrestricted response maps. To index every such map with a fixed-width code takes $4^n$ bits in the worst case. This does not imply evolved laws are arbitrary. Biology must have structure for generalisation to be possible. [Capacity.lean](Capacity.lean) proves the fixed-decoder bound and a diagonal counterexample to pricing every binary law with just one input-sized word. It also proves that any unconstrained binary law can be changed on a missing input without changing a single observation. The proofs concern finite information, independently of any assumptions about the biochemical interpreter.

There are two different tests for unification. If DNA strings are the target, let $B_0$ be the cost of a competitive existing archive. A shared explanation with total extra setup $S$ and residual cost $R$ wins exactly when $S+R<B_0$ after common information cancels. For example a further gain of 0.001 bit per base across the first eukaryotic scenario could pay for up to 1.16 TB of new shared machinery at break-even. This is a hypothetical conversion, not an observed gain. If DNA is an input to both phenotype predictors, its cost cancels. The budget comes from fewer prediction errors and reduced model costs on the outcomes. Neither calculation fixes the number of axiom systems.

## Reproduction and open question

Run in this folder with Python 3.12.16 and Lean 4.16.0. The arithmetic uses aggregate literature counts only, with exact integer and decimal conversions. No random model or private sequence data enter the calculation. [Checks](checks.json) · [Lean dependencies](verification.txt).

~~~bash
nohup bash replay.sh >replay.log 2>&1
~~~

- **Goal** — Bound the shared information in hereditary descriptions at a fixed predictive tolerance.
- **Where I stopped** — Neither an unbiased species census nor a representative across-species compressed archive with matched phenotype data is available here.
- **Clues toward a solution** — The additional cost in a human panel depends strongly on the reference set. An apparent saving could be shared ancestry with little predictive content about a trait.
- **Likely unlock** — Separate the archive of inputs, the rule mapping inputs to observations and the corrections required when that rule fails.
- **Smallest discriminating experiment** — On an existing public comparative data set, hold out whole lineages, compare prediction against an ancestry-only baseline, and charge any extra state. Report gains for DNA and for observed traits separately. Include a control that breaks trait association while preserving broad lineage structure.
