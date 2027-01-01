# Can two mathematical languages teach each other to compress?

**The largest benefit came from discovering a useful part in one language and reusing it inside an expression whose remainder was cheaper in the other.** The same parts could then be translated into a single language at modest cost on that test. A network trained on sums of the learned parts became a better guide to symbolic search. A simple algebraic rule was usually stronger.

This is a small test of the [original SAN idea](../../MISSION.md). Fit a form, examine its parts, pool repeated structure, store the exceptions and allow the operation to be undone. None of the experiments use H-ASA. The two languages are powers $x^k$ and falling factorials $F_k(x)=x(x-1)\cdots(x-k+1)$, with $F_0=1$. Both are bases of the same integer polynomial space. This distinction matters for any inference about axioms.

[Primary protocol](PROTOCOL.md) · [Routing follow-up](FOLLOWUP.md) · [Teaching follow-up](REPLAY_PROTOCOL.md) · [Numerical summary](results/summary.json) · [Reproduce](replay.sh)

## Which part of the advantage needs two languages?

The [learner](abstract.py) gets exact [forms constructed from ten values](algebra.py). It mines repeated groups of terms, proposes larger groups, charges for each definition and optimises the cost of a reference plus the leftover expression. The stored dictionary can then act as a new primitive vocabulary. Expanding references recovers every coefficient. The learner never gets family names, source language, planted parts or their assignments.

One example from seed 73001 is $2x^7-3x^8-3x^9-2F_2-F_3-2F_7-22$. Committing to one alphabet early can hide a repeated part in a long expansion. A reference to a learned part lets the remaining terms use the other alphabet.

The following means are **bits per held-out polynomial**, including a new dictionary header for every 512 polynomials. Each column has six independently generated banks and 3,072 distinct test polynomials. Columns two and three share banks. A lower number is better. All transmitted polynomials were recovered exactly.

| Learning and storage choice | One part plus context | Two parts from one source | One part from each source |
|---|---:|---:|---:|
| Choose a basis for each whole form, no dictionary | 42.47 | 54.50 | 153.06 |
| Mine and store only in powers | 106.39 | 128.19 | 147.68 |
| Mine and store only in falling factorials | 82.43 | 99.88 | 104.54 |
| Train two separate dictionaries on all observations and route each form | 32.89 | 46.25 | 101.72 |
| Split training by cheaper flat code, then route each form | **30.43** | **43.32** | 149.20 |
| Learn together, then translate all definitions and data into powers | 85.51 | 110.44 | 47.87 |
| Learn together, then translate everything into falling factorials | 69.89 | 89.84 | 53.18 |
| Learn together, choose the basis per definition and remainder | 31.39 | 43.95 | **44.06** |

**Routing is an important alternative explanation.** In the first test only 3 of 2,492 selected calls had strictly opposite preferences for the body and the remainder. Routing two separate dictionaries was better. The follow-up deliberately changed composition while freezing discovery. Strictly opposite preferences occurred in 0 of 3,020 calls for same-source sums and 3,072 of 3,072 for cross-source sums. The latter test favours this mechanism by construction. On the twelve single-source subsets of the first experiment a mixed code always cost more, by 0.99–1.03 bits per form.

**Learning with both and keeping both are different decisions.** For the last column, translating the jointly discovered parts into powers got most of the benefit. Allowing a hindsight choice of the best translation for an entire test bank cost 46.29 bits, against 44.06 jointly. The mean header sizes were 1,820 bits in powers and 450 mixed. A second decoder costing an additional 1,949 bits per 512-form batch would wipe out the mean saving over a fixed power translation. Both decoders are shared software here. Reprice for a different batch size or deployment.

**Two execution engines were unnecessary.** For a fixed library $M$ including the empty call, reference cost $r$ and one residual language flag, the per-item price is

$$
r+1+\min_{m\in M}\min_{s\in\{A,B\}} L_s(f-m)
= r+1+\min_{s\in\{A,B\}}\min_{m\in M} L_s(f-m).
$$

The order of the two finite minima can be exchanged. Store each definition in its shorter form and expand it into the chosen task basis at use. This [control](compositions.py) matched all mixed prices exactly. Constraining each nonempty call to use its stored basis for its residual cost 149.72 bits on the cross-source test. The saving comes from what is stored and which translations are possible. No stronger logical system follows.

## Can a mathematical model teach the network, and the network guide it back?

An exact search supplies labels for a [48-unit neural recogniser](recognise.py). In return, the recogniser proposes two dictionary entries. The coder checks both and the empty call at exact prices. A proposal mistake costs bits. It cannot silently alter the polynomial. The network has no authority to certify mathematics.

On the first 3,072 tests the raw-value network found a minimum-price edit on 2,795 (91.0%). The same architecture using both coordinates found 2,959 (96.3%). Power alone achieved 2,758, falling factorials 2,911, permuted teacher labels 895 and frequency 956. The algebraic matcher, counting equal nonzero coefficients, achieved 3,019. Even with the same information, changing coordinates helped the bounded learner. On the first cross-source transfer test the two-coordinate network fell to 1,650/3,072, below raw values at 1,845. Exact matching reached 3,052. See [transfer data](results/transfer.json).

We then tested whether the learned library could generate its own teaching examples. Six fresh banks, same 640-example budget. The [simulator](teach.py) only sees learned entries. It adds two, replaces the constant with one outside the test range and obtains a label from exact pricing. There is no overlap of complete polynomials. The observed-only and simulated groups share 320 examples. The latter gets 320 generated examples instead of the other 320 observed ones.

| Proposals on fresh banks | Single part, optimal edit | Same-source sum | Cross-source sum | Cross-source bits |
|---|---:|---:|---:|---:|
| Raw values, 640 observed | 89.0% | 76.5% | 67.8% | 49.77 |
| Both coordinates, 320 observed | 92.0% | 86.7% | 63.7% | 66.90 |
| Both coordinates, 640 observed | 95.2% | 91.6% | 60.7% | 72.92 |
| Both, 320 observed and 320 generated | 93.0% | **96.9%** | 94.7% | 48.68 |
| Exact coefficient matching proposals | **97.5%** | 94.5% | **99.7%** | 44.43 |
| Full pricing | 100% | 100% | 100% | 44.42 |

Each percentage counts tied optima as successes among 3,072 test cases per column. Generated examples helped on cross-source sums in all six banks, with a slight cost on ordinary cases. The worst missed edit still cost 180 extra bits versus 2 for matching. The raw-value network with simulation got only 70.7% of cross-source edits optimal but used 48.49 bits on average. **Counting optimal choices alone hides the size of rare failures.** [All arm decisions](results/teaching.json).

### Did this save time?

On the original test the trained mixed recogniser reduced the number of exact prices from 16 to 3, but took 0.934 ms versus 0.552 ms for the full C search per batch of 512. A repeat gave 0.920 versus 0.541 ms. The Python reference pipeline including interpolation and serialisation took 27.11 versus 24.69 ms on the first pass. Each timing is the median of per-seed medians. The network also needed 239 ms of training and 14,656 bytes of floating-point parameters per bank. It can be discarded after encoding. Joint dictionary mining took 76 ms versus 47 ms in powers and 44 ms in falling factorials. Timings describe these implementations on a shared CPU.

After one-time decoding (6.93 ms), both polynomial predictors run precisely the same array operation on identical integer coefficients. Measured prediction times were 0.051 and 0.063 ms for 512 forms at six arguments. No inference speedup is claimed. A more expensive verifier could change the search comparison. The measured warm gap would require roughly 57 additional nanoseconds per avoided check just to break even, before training and any penalty for missing cheaper codes.

## Did the original operations reappear?

A separate [numeric positive control](check_forms.py) withheld four operations from the [earlier projector vocabulary](https://github.com/jutaipal/self-abstracting-networks/blob/3b6b362746ffbc1951fdaa24def2e8eda3434d54/san/hasa/math_graph_projector.py). For 32 anonymous output columns on 192 random input rows, [fit and pool](forms.py) first solves for small integer weights using variables, all pair products, thresholds, and identity or nonnegative square-root links. It then traverses the fitted trees, replaces variable identities and optionally literals with typed parameters, and selects repeated bodies only if the total tree code shrinks.

The selected definitions in every seed were $u u$, $c u$, $-1+2\,\mathbf{1}_{u\ge0}$ and $\sqrt{u u+v v}$. They correspond to square, scale, sign and radial norm. The tree code fell from 185 to 103 bytes including definitions and arguments. There were zero mismatches on 196,800 fresh scalar predictions across six seeds, including an all-zero row and inputs beyond the fitted range. The expanded trees took 0.623 ms and the supplied formulas 0.615 ms per batch. This small difference gives no formal equivalence guarantee. Numeric fitting and pooling cost a further 5.35 and 38.56 ms. A shared row permutation produced zero accepted fits out of 192. Sine stayed out of reach.

**These are deliberately favourable operations.** Products, thresholds, coefficient fitting, root and an integrality restriction were provided. The radial target uses the ideal NumPy square root and zero offset. It does not reproduce the repository's finite Heron iterations for every input. Test predictions use the same functions in new rows. The byte model has one byte for the dictionary count, one per operation, variable or typed hole, an extra signed byte for literal constants, and one call byte plus one byte per distinct actual argument. The uncompressed and expanded trees are identical. The byte model is specific to these small trees.

## Where the wormhole is

In the repository's [barrier theory](https://github.com/jutaipal/self-abstracting-networks/blob/e890128019585d93a205693daab7df5136b39369/adversarial_self_abstractor/particular/music_demo/proofs/WormholeTheory.lean), reachability depends on the allowed edits and their prices. Changing the order in which a network tries existing edits can save search effort while leaving the minimum barrier unchanged. The [transient bridge result](https://github.com/jutaipal/self-abstracting-networks/blob/e1d3d0d12f6be0ea04dd4d3a95dda67dd1198934/inference_self_abstraction/proofs/WormholeFluidAndRoleTheory.lean) also allows discovery aids to be removed.

For the four disjoint root families above we solved a finite path problem. An absent definition costs zero. Installing body $i$ costs $d_i$ bytes and substituting $k_i$ occurrences saves $k_i g_i$. The four triples $(d_i,g_i,n_i)$ are $(3,1,8)$ twice, $(8,5,8)$ and $(8,6,8)$. Reverse edits are available. We minimised the maximum increase over the initial 185 bytes along paths to the final 103.

| Largest number of uses installed with a definition | Minimum peak increase |
|---|---:|
| 0 | 3 bytes |
| 1 | 2 bytes |
| 2 or more | 0 bytes |

With separate installation every first move costs at least three. Installing the cheapest body and using all eight copies releases five bytes. A second cheap body releases five more, enough for the remaining bodies. With two uses, the sign body alone can start at $8-2(6)=-4$ and free more space thereafter. No path can beat a zero peak that includes the start. [Minimax search](barrier.py) verified all nine bundle sizes. This is a barrier-optimal shortcut within that graph, independent of how the edits were proposed. It excludes other rewrite systems, temporary workspace, search costs and any extra fee for the bundled instruction.

## Reproduction and scope

From this directory with GCC, Python 3.12 and NumPy 2.3.5, run

```bash
nohup bash replay.sh replication > replication.log 2>&1
```

The [six tests](test_math.py) cover pricing, byte-for-byte restoration of polynomial coefficients, teacher determinism, disjoint identities, basis conversion and an extrapolation counterexample. All 18 deterministic output files from the fresh experiments were byte-identical on a second execution. The [first](results/timing.json) and [repeat](replicate/timing.json) timings vary. Pilot outputs predate the one-source control. The [tree timings](results/forms_timing.json) are separate.

- [Tasks](tasks.py) generate two private banks of eight familiar three-term parts plus two novel parts each. Every example adds a varying intercept and perturbs another coefficient. For each primary seed, 320 identities train the dictionary, 640 train the proposal model, 160 check it and 512 test it. Complete identities are disjoint. Reuse of subexpressions is intentional. Ten consecutive values identify a polynomial of degree at most nine. A product of ten consecutive factors vanishes at all observations and differs by $10!$ at ten. No degree-free extrapolation follows.
- [Price](price.c) uses two mode bits, five dictionary-size bits and fixed-width references including an empty option. Each sparse expression uses an Elias gamma count of nonzero terms plus one, then four index bits, a sign bit and gamma-coded magnitude per term. Mixed expressions pay one basis bit each. Dictionaries are learnt greedily from recurring groups of two through four terms with support at least six and at most 96 proposals per size and basis. A prefix of at most 31 entries is chosen by training length. The one-call search is exact given the resulting library. The dictionary and the supplied bases are not globally optimised.
- In [primary data](results/summary.json), the two bases together recovered 89 of 96 planted parts, powers 46 and falling factorials 47 by exact polynomial equality. The generator deliberately rewards three-term grouping. Within-source coordinate permutations still saved 1.75 bits per polynomial versus 11.08 intact. On the 672 cases with unseen parts, the mixed payload grew from 42.04 to 44.51 bits before header costs. These are diagnostic controls. No discovery p-value is inferred from 3,072 correlated uses.
- The neural and symbolic models have different roles. [DreamCoder](https://arxiv.org/abs/2006.08381) is a direct precedent for library growth and neural training from generated problems. [Davies et al.](https://doi.org/10.1038/s41586-021-04086-x) demonstrate machine learning guiding mathematical conjectures. [AlphaGeometry](https://research.google/pubs/solving-olympiad-geometry-without-human-demonstrations/) illustrates symbolic deduction supplying neural training examples. This test does not address the Riemann hypothesis.
- **Goal** — learn whether new primitives or genuinely different deductive assumptions are worth retaining. **Where I stopped** — both coordinate transforms, the degree bound, addition for simulated examples and the rewrite grammar were supplied. **Clue** — early translation hid recurring groups, while translation after mining preserved much of the benefit. **Likely unlock** — learn the transformations under a code that charges the interpreter and checks every translation. **Smallest discriminating experiment** — withhold one transform, introduce a third unseen family and compare independent discovery, temporary translation and persistent joint coding at matched memory and time. Biological and real theorem-proving evaluations remain pending.
