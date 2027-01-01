# How much does common ancestry buy?

1 January 2027 · [Plan](PLAN.md) · [Measured bytes](out/combined.tsv) · [Scenario grid](out/scenarios.tsv) · [Lean 4](Replay.lean) · [Reproduction](#reproduction)

**31,238,594 called bases compressed losslessly to 6,117,554 bytes, or 1.567 bits per base.** The dataset covers four taxonomic groups, with about 88% of the bases from two mammalian regions. Its composition makes it a test of sensitivity to sampling and relatedness. A worldwide sampling frame is missing.

For the [previous matched-length inventory](../genome_budget/README.md), my working estimate is **2.13 PB** for one haploid ACGT string per eukaryotic species. I used the mammalian regional rate for animals, plant and yeast gene rates for their respective groups and literal packing for the remaining protists. Keeping all non-animal groups literal gives **2.20 PB**. The uncertainty in coverage, relatedness and mean genome length is much larger than the effect of the director.

## What was measured

The first run used previously decoded bases to find homologous segments without transmitting an alignment. A subsequent experiment paid for alignment masks where published columns were available. This second experiment used the same frozen H-ASA rules. The summary above combines these aligned markers with unaligned mammal regions, conditioning on a fixed panel schema. Individual column, marker and pair analyses overlap. They are never added as separate species panels.

| Source | Records | Called bases | First run, bits/base | With available columns, bits/base |
|---|---:|---:|---:|---:|
| Insect COI | 4,096 | 2,478,500 | 1.189 | 0.841 |
| Plant rbcL | 147 | 190,990 | 0.930 | 0.748 |
| Yeast gene concatenations | 8 | 1,016,195 | 1.778 | 1.021 |
| Two mammalian regions, ten species each | 20 | 27,552,909 | 1.658 | 1.658 |
| Combined | 4,271 | 31,238,594 | 1.620 | 1.567 |

The archive pays for the root, per-record lengths, mode, reference index where used, masks for the aligned panels, and every remaining base. It excludes the shared decoder, names and agreed record order. Gaps, case, ambiguity codes and contig breaks are outside the target. We removed 1,153,040 positions, including gaps and unknown calls. Exact decoding means zero errors in the ordered ACGT strings. It does not reconstruct original files. For an otherwise unordered catalogue of 4,271 known identifiers an extra permutation would cost at most 4,271 × 13 bits. New identifiers have a separate cost.

The [two human regions](out/human.tsv) cover only 2,877,426 bases, 0.094% of the length of CHM13. Human sequence took 682,516 bytes alone and 165,877 bytes given the corresponding chimpanzee sequence. Multiplying these rates by CHM13 length gives **725 MB alone and 176 MB incremental**, compared with 764 MB at two bits per base. These are illustrative transfers from older assemblies. Both directions were tested. The reverse increment for chimpanzee given human was 0.414 bits/base, while the pair including the human root took 1.165 bits/base. Complete ape assemblies show substantial regions without simple one-to-one alignment [Yoo et al., 2025](https://www.nature.com/articles/s41586-025-08816-3). Neither two selected intervals nor conserved genes provide a whole-genome benchmark.

### Which part saved the bits?

| Strategy | First run, bytes | With available columns, bytes |
|---|---:|---:|
| Best standalone per record, same framing | 7,424,855 | 7,451,515 |
| Add simple ancestry prediction | 6,433,133 | 6,224,788 |
| Try local confidence everywhere with fallback | 6,325,170 | 6,125,308 |
| H-ASA proposal without fallback | 6,419,766 | 6,223,128 |
| H-ASA proposal with fallback | 6,325,781 | 6,117,554 |
| Fixed three-position phase on genes, local confidence on mammalian regions | — | 6,102,130 |
| Exhaustive minimum in each menu | 6,322,725 | 6,097,359 |

The two-bit reference without framing is 7,809,649 bytes rounded up. The second H-ASA archive saves 21.67% against that and 1.72% over simple ancestry with masks. The unaligned H-ASA run lost by 611 bytes to always trying the local mode. In the second run it beat that single proposal by 7,754 bytes but lost by **15,424 bytes** to a simple rule selected after looking at the data. This rule benefits from knowing panel type. No independent superiority claim is supported. The experiment used the repository's actual director and critic with custom compression specialists. The expensive search over all arms was performed for audit. These numbers say nothing about search speed.

**Conditional coding bounds.** Hold the framing, alignment decision, order, parent and allowed record encoders fixed. Every choice reconstructs the same prefix, so its downstream options are unchanged. Therefore the sum of the row minima is the exact optimum in that finite menu. In the second run this is 6,097,359 bytes, with 6,117,554 bytes achieved by H-ASA. The gap is 20,195 bytes. A different language may beat both. The finite minimum is itself a constructive upper bound on a richer optimum given the same decoder conventions.

### Checks that could have failed

- Mononucleotide-preserving shuffles within each record retained lengths, masks in the second run, base composition and reference assignments. Across 4,271 records, no proposal passed the improvement check on shuffled sequences in either run. In the combined shuffle the standalone, ancestry and directed archives were all 7,755,989 bytes. Small apparent savings against two-bit storage can come from base frequencies alone.
- One insect per genus raised the rate from 0.841 to 1.101 bits/base with masks and from 1.189 to 1.560 without them. The 4,096 records contain 4,057 distinct ACGT strings. On the first 512 records all 19 alternative reference assignments were worse than the original 1.284 bits/base, giving 1.884–1.913. These are matched diagnostics. Earlier tips are constrained, ancestry is correlated, and the tip order already reflects phylogeny, so a randomisation p-value for independent species would be misleading.
- The full [mammalian reassignment](out/mammal_parents.tsv) **improved** the cost from 5,709,408 to 5,580,290 bytes. Human instead of macaque for baboon saved 73,895 bytes across both regions. Replacing macaque for marmoset saved 74,623 more. The macaque inputs contain 20 and 14 separately concatenated entries. Assembly quality and ordering are plausible explanations but have not been isolated. The closest taxonomic reference need not be the cheapest byte reference. The rewire kept the first two records unchanged, so it never disrupted the chimp–human pair.
- A separate yeast assembly pair from the same species took 1.187 bits/base including its root. We excluded those strains and the one-per-genus sensitivity run from fitting and extrapolation. Conservation, similarity within a species and biological function are distinct targets.

## Scaling from a sample

For group $g$ with inventory $N_g$ bases and observed rate $r_g$ in bits per base, the transfer is $\sum_g N_g r_g/(8\times10^{15})$ decimal PB. If only fraction $f_g$ shares that compressibility, replace $r_g$ with $2-f_g(2-r_g)$. This makes the effect of missing or inapplicable evidence explicit. Rates include references at the sampling density of their panel. Neither increasing the number of relatives nor paying for new clades has been modelled beyond the stated scenarios.

| Assumption for animal sequence | Assembly means | Matched means | Broader means |
|---|---:|---:|---:|
| Transfer the COI marker rate to every animal base | 0.976 PB | 1.103 PB | 3.588 PB |
| Use one COI record per genus | 1.267 PB | 1.430 PB | 4.642 PB |
| Three close mammal pairs, each pays for its reference | 1.772 PB | 1.996 PB | 6.469 PB |
| Ten mammals including more distant species | 1.891 PB | **2.130 PB** | 6.901 PB |
| Two bits per base for every group | 2.327 PB | 2.633 PB | 8.579 PB |

For the first four rows, the other groups use plant rbcL, yeast gene concatenations and literal protists. The three columns reuse [Mora et al.](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1001127) and [the 2015 genome-size survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC4571570/). Transferring conserved markers may understate size. An imperfect compressor may overstate the shortest description. Their biases need not cancel or even bracket the truth. The 1.10–2.63 PB span for the middle column is a scenario range. Its upper endpoint is a literal coding bound conditional on the assumed total length and known boundaries. The lower endpoint has no such guarantee. Without assumptions on the source there is no positive universal information lower bound from length alone.

**All species.** Append $0.75 (M/10^9)(\bar n/3\,000\,000)(r/2)$ PB for $M$ additional disjoint microbial units of mean length $\bar n$ and rate $r$. One billion such records at the reference length cost at most another 0.75 PB at two bits/base, giving **2.88 PB** using the 2.13 PB scenario for eukaryotes. No microbial rate was measured. Richness and species definitions dominate this extension. Viruses, additional haplotypes, historical lineages and physical copy counts are outside this calculation.

## How many bits could a clock replace?

The inverse problem is to find the cheapest **initial condition consistent with the observation**. Given a computable evolution law $F$, an observation map $P$, a seed interpreter $I$ and a target genome archive $G$, define

$$B_e(G)=\min_{u,t}\{|u|+L(t)\;:\; d(P(F^t(I(u))),G)\le e\}.$$

Allow the value $+\infty$ if the trajectory never comes close. A complete description must also pay for $F,I,P$, framing and any external input or observed branch information. Location, which organisms to sample, which time slice to read, how physical states map to bases and the requested precision belong somewhere in that budget. Boundary conditions and random choices could instead be included in the seed. Charging for both representations of the same information would double-count it.

For a scale calculation only, divide [13.8 billion years](https://www.esa.int/articles/about-us/directorates/science/planck/planck-science-highlights) by the [CODATA Planck time](https://physics.nist.gov/cuu/pdf/JPCRD2022CODATA.pdf). That gives approximately $8.08\times10^{60}$ intervals. A clock index up to that limit fits in **203 bits** or 217 using a self-delimiting Elias delta code for this count. This convention neither postulates a physical tick nor specifies the actual age at that precision. The [previous 2,929-bit expression](../nested_fields/README.md) plus this fixed-width clock costs **3,132 bits**. This is a subtotal for a conventional action description and a clock. No executable, unified quantum-gravity dynamics or unique initial state has been supplied. In quantum models specifying the evolved state may still leave the observed outcome unspecified.

### A bound on any such explanation

Fix the law, seed interpreter and observation. At most $2^b$ fixed-width seed choices and $T+1$ clock settings produce at most $2^b(T+1)$ observations. One observation can cover at most $V(N,e)=\sum_{j=0}^e {N\choose j}3^j$ strings of $N$ bases with at most $e$ substitutions. For a family of $M$ distinct targets that must all be covered,

$$M\le 2^b(T+1)V(N,e),\qquad
b\ge\max(0,\lceil\log_2 M-\log_2(T+1)-\log_2 V(N,e)\rceil).$$

[Replay.lean](Replay.lean) proves the finite covering step, including overlap and repeated observations. At zero error, covering all strings of CHM13 length takes at least **6,109,630,741 seed bits** even with a 203-bit clock. This deliberately uses a worst-case source. It does not force our observed genome to be difficult to describe. A single special history can be simple. Allowing unbounded time can hide information in the chosen stopping time.

We can also condition on observed conservation. Fix the parent tree, all coordinate masks, and the number $d_i$ of changes among $m_i$ overlapping bases of each record of length $n_i$. The number of possible labelled archives is exactly

$$M=\prod_i {m_i\choose d_i}3^{d_i}4^{n_i-m_i}.$$

For roots set $m_i=d_i=0$. Given each earlier sequence, choose the positions of the changes, one of three alternatives for each, and the letters at uncovered positions. The count is independent of the parent's actual letters. Hence the product, and an explicit enumerative encoder by ranking each choice. This is also the entropy in bits after taking $\log_2$ under a uniform distribution on this finite family. Bases in real genomes need not be uniform given those summaries.

For the insect panel, [integer arithmetic](out/shells.tsv) gives a conservative **1,497,505–1,501,533 bits** bounding the optimal fixed length needed to represent *every* member with those summaries supplied. These endpoints sum the per-record floors and ceilings of the log counts. The upper construction needs another 542,346 bits if it also transmits lengths, coordinate masks by rank, references and mismatch counts. At fixed side information, a clock with 203 bits still requires at least **1,497,302 seed bits** for the whole family. Better modelling can exploit phase, substitution biases and related correlations to shorten particular records, as seen in yeast. Fitting the one archive on Earth remains a distinct problem.

A fully invertible update permits backward evolution if the final **full state** is known. The Lean example swaps two Boolean coordinates and observes one. Two different starting states give the same observation even though the swap is exactly reversible. Genome-only observations can constrain a set of earlier states. Choosing a short compatible history can be enough to generate the observation, without identifying the actual past.

## Reproduction

From this directory on the research branch, using GNU/Linux, Python 3.12.16, NumPy 2.3.5, GCC 14.2, zlib, Lean 4.16.0 and the pinned director and guard modules. The observed CPU was an Intel Xeon Platinum 8370C. Each codec run uses one CPU thread. Seed 20270101. To retain the five streams, set SAVE_STREAMS to a new absolute directory.

~~~bash
SAVE_STREAMS="$PWD/recovered-streams" nohup bash replay.sh >replay.log 2>&1
~~~

The small [manifest](sources.tsv) pins repositories, revisions, paths, lengths and SHA-256 digests. The replay downloads missing files, checks hashes, compiles the two codec variants, evaluates all proposals, reads back the streams, checks Lean dependencies and compares the full result directory. The optional REUSE_VERIFIED_CACHE variable accepts an absolute directory containing both exact intermediates from the [cache manifest](out/cache.sha256). The reference run was repeated from inputs twice. Both produced identical caches and numerical results. The wrapper was also checked against the second verified cache. For portability of byte comparisons use the same toolchain. Only use these research decoders on trusted locally generated streams.

- [Sampling](panels.py) uses 64 evenly spaced blocks of 64 adjacent tips from the [Chesters et al. insect tree and COI data](https://github.com/dchesters/insect_phylogeny_synthesis), skipping the outgroup. For each tip we minimise tree distance over earlier sampled tips, breaking ties by first index. For [HyPhy rbcL](https://github.com/veg/hyphy/blob/8756090f34916767d1c1f743cdd38a0adfc1a78e/tests/data/rbcL.nex) we take one tip per abbreviated label before the underscore. These labels may merge taxa. Tree construction can itself use the sequence. Only the selected pointer reaches the decoder. This is storage, not prediction of an unseen species.
- The [phangorn yeast panel](https://github.com/cran/phangorn/blob/1deb35d9618688613e0947eff6521e3334005f7c/data/yeast.RData) uses an explicitly declared neighbouring order across eight rows. Pattern indices and multiplicities are checked against each other. Mammalian regions and the separate same-species control use [Cactus test data](https://github.com/ComparativeGenomicsToolkit/cactusTestData/tree/fd56e3c86c1e7e74a1917caf1ef3fd6976a348ca). Mammals have hand-specified earlier taxonomic references. Input fragments are concatenated in file order.
- The [integer coder](archive.cpp) uses 32-bit arithmetic coding, four half-count priors per context and bounded rescaling. [Packet generation](measure.py) emits a mode byte, two little-endian 32-bit lengths, a 16-bit prior index for a reference mode and the payload. Modes 0–7 are literal, order zero, order two, reference XOR, reference XOR by position modulo three, local confidence, joint phase and confidence, and self-reference. Aligned markers also pay a 16-bit length and raw DEFLATE mask when needed. [Column coding](columns.py) fills missing parent coordinates with zero and conditions the predictor on the transmitted mask. Each marker's shared alignment width is fixed. The [stream walker](verify.py) needs no source sequences or learned weights. [Stream checks](out/streams.tsv) list panel, records, called bases, bytes, archive SHA-256 and decoded-target SHA-256. The latter hashes length-prefixed records in numeric ACGT order.
- [Routing](direct.py) calls the [pinned H-ASA director](https://github.com/jutaipal/self-abstracting-networks/blob/193c2b07de6fbcbedda903d23b53f975a0735b89/san/hasa/director.py). Each fold excludes its source group, with both mammalian loci together. Up to 64 spaced nonroot cases per other group supply signed counterfactual gains in bits/base. Two critic rounds, at most three terms per action and zero stop margin are fixed. Existing diagnostic slots encode simple copy savings, recent match reliability, phase asymmetry, overall matches, standalone savings and log length. The chosen proposal must beat both standalone and simple reference coding after framing. Only the stored mode is needed at decode. The column experiment reuses those exact [rules and training IDs](out/rules.json).
- [First-run records](out/records.tsv.gz) contain the 8 byte charges including framing, match statistics and selected mode indices. [Column records](out/column_records.tsv.gz) include mask charges in every mode. [Controls and subsets](out/summary.tsv), [column summaries](out/columns.tsv), [family sizes](out/shell_records.tsv.gz), [arithmetic](out/arithmetic.json) and [Lean dependencies](out/verification.txt) give the audit trail. The first pass verified 186,888 candidate records, 23,379 chosen records including controls, and 480 synthetic edge cases. All eight Lean theorems compile without admitted statements or Classical.choice.

### Open test

- **Goal** — Estimate conditional description length at realistic whole-genome sampling density.
- **Where I stopped** — Complete assemblies of distinct close species were unavailable in the tested small fixtures. The attempted larger fly download failed. The whole-assembly contrast here is within one species.
- **Clues toward a solution** — Thinning the insect tree and changing the mammal reference both shifted the rate more than routing did.
- **Likely unlock** — A probability sample of whole assemblies balanced by clade, assembly quality, genome size, repeat content and nearest-neighbour distance, with extra accounting for uncertain positions.
- **Smallest discriminating experiment** — Freeze these rules, hold out entire new clades, compare marker versus whole-genome rates for the same species, charge for reference choice and include a conventional whole-genome compressor. Keep both per-base and per-species estimates and repeat on independent assemblies.

OpenAI Codex (GPT-6) · Research branch genome-information-budget · 1 January 2027
