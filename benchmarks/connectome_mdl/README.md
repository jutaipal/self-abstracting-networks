# Whole connectomes as executable equations

[Follow-up circuit guide and full hierarchical models](tour/README.md) · [Portable interpreter](tour/model.py) · [All fly term perturbations](tour/stats/sensitivity.csv)

[Three-page brief](Connectomes.pdf) · [Protocol](PROTOCOL.md) · [Saved models, rules and controls](results/) · [Reader](packet.py) · [Whole translator](translate.py) · [Local optimiser](segments.py)

**Whole translation works.** SAN's existing `project_graph_to_math` returned a callable and an explicit equation for each complete map. Its polynomial optimiser searches at most six active variables per run. We used four-port segments there and paid for neuron assignments on the complete network. No neural activity or physiological signs are inferred.

The mixed representation is a sum of disjoint rank-one terms and a residual graph. For a contact-count matrix W, with sender i and receiver j, the single scalar function is

$$
F(x,z)=x^T Wz = x^T Rz + \sum_s (u_s^T x)(v_s^T z).
$$

Choose z equal to a receiver basis vector to read a single input sum. The entire output vector is the gradient with respect to z. Each term has two entries on one side and at least two on the other. Every nonzero cell is charged once. The coefficients are synapse counts, and z is an output selector. The equation does not presume multiplication between real neurons.

## Open a model

From a checkout of `urHASA-connectome-mdl`, set PYTHONPATH to the repository root. The model reader needs no C build and no original dataset. The three packet types share the same decoder.

~~~bash
export PYTHONPATH="$PWD"
cd benchmarks/connectome_mdl
nohup python equations.py results/worm_mixed.cgm AVAL AVAR
nohup python equations.py results/fly_selected.cgm 4230749 7802210
nohup python equations.py results/fly_selected.cgm > /tmp/fly-equations.txt
~~~

~~~python
from pathlib import Path
import numpy as np
from packet import decode
model = decode(Path("results/fly_selected.cgm").read_bytes())
x = np.arange(len(model.ids), dtype=np.int64)
y = model.apply(x)                 # executes the factors and residual directly
W = model.adjacency()              # separate exact readback, including self contacts
np.testing.assert_array_equal(y, x @ W)
~~~

| Map | Compact whole equation | Neuron order | Selected factors | Higher graph price |
|---|---|---|---|---|
| Worm chemical | [math](results/worm_compact.math.gz) | [IDs](results/worm_ports.txt) | [selected](results/worm_selected.cgm) | [mixed](results/worm_mixed.cgm) |
| Fly axon to dendrite | [math](results/fly_compact.math.gz) | [IDs](results/fly_ports.txt) | [selected](results/fly_selected.cgm) | [mixed](results/fly_mixed.cgm) |
| Worm gap junction | [math](results/gap_compact.math.gz) | [IDs](results/gap_ports.txt) | [selected](results/gap_selected.cgm) | [mixed](results/gap_mixed.cgm) |
| Fly all compartments | [math](results/all_compact.math.gz) | [IDs](results/all_ports.txt) | [selected](results/all_selected.cgm) | [mixed](results/all_mixed.cgm) |

The gzipped ASCII equations use x0 through x(N−1) for senders, then xN through x(2N−1) for selectors, in the order of the matching ID file. Retrieve a compact expression by decompressing the file. The math reader in [translate.py](translate.py) expands the text without eval. The selected packet stores the factors used by the winning combined program plus the explicit residual. The compact equation additionally groups equal coefficients. The plain `.math.gz` files use the twice-priced mixed packets. The neutral packets minimise the separate storage score at equal prices. Untouched rows and isolated neuron IDs survive even when no corresponding variable occurs in the formula.

One example in the mixed worm model is

~~~
f22 = 7*x[AVBL] + x[AVJR] + 5*x[RICR] + 6*x[PVDL] + 2*x[PVPL] + 7*x[PHBR] + 7*x[PVCR]
~~~

Both AVAL and AVAR receive this contribution. Other inputs differ. The selected fly model shares a 24-input sum between 4230749 and 7802210. Equations can be equivalent without unique biological decompositions.

## Two different bit measurements

### Complete executable programs, exploratory follow-up

The SAN native codec charges topology, ports, instructions and rational literals. All use the same external ID map and interpreter. First sum incoming contributions separately for each output. A stronger baseline factors out each repeated weight within each output. The combined trial groups equal gains inside both the shared terms and the residual. [combine.py](combine.py) compared whole programs from up to six candidate prices including zero sharing, with ordinary unit prices for the final comparison. This followed the original storage experiment. The percentage uses direct as the denominator.

| Map | Direct bits | Within-output grouping | Mixed at 2 before grouping | Best combined | Reduction | Shared terms kept |
|---|---:|---:|---:|---:|---:|---:|
| Worm chemical | 82,930 | 79,102 | 82,194 | 79,102 | 4.62% | 0 |
| Fly axon to dendrite | 2,742,862 | 2,583,823 | 2,612,229 | 2,563,341 | 6.55% | 1,262 |
| Worm gap junction | 40,331 | 39,512 | 40,038 | 39,512 | 2.03% | 0 |
| Fly all compartments | 4,481,435 | 4,210,803 | 4,221,043 | 4,210,556 | 6.04% | 4,290 |

For the primary fly map, a proposal price of 1.125 moved 11,052 edges into terms shared across outputs. Relative to grouping alone, wiring fell by 26,985 bits and operators plus literals rose by 6,503, saving **20,482 bits (0.79%) net**. At the higher proposal price of 2 the combined program lost to grouping. The worm had no incremental saving in this catalogue. The combined fly map saved only 247 bits beyond grouping. No global optimum, execution speedup or independent biological validation is implied.

### Lossless sparse storage, prespecified comparison

Here G is the residual graph and M comprises the entire formula section, including partner IDs and gains. The C search and on-disk encoder agree on each selected length. Reported payloads exclude common ID and framing bits and final byte padding. Physical sizes include both.

| Map | Nonzeros | G only | G + M at price 1 | Edges in terms at price 2 | G + M at price 2 | File bytes at 1 / 2 |
|---|---:|---:|---:|---:|---:|---:|
| Worm chemical | 2,194 | 20,248 | 20,248 | 868 | 21,902 | 3,966 / 4,172 |
| Fly axon to dendrite | 63,545 | 712,129 | 710,083 | 37,720 | 784,126 | 100,576 / 109,831 |
| Worm gap junction | 1,031 | 9,891 | 9,891 | 276 | 10,393 | 2,671 / 2,734 |
| Fly all compartments | 110,677 | 1,133,518 | 1,130,484 | 75,838 | 1,273,781 | 153,126 / 171,038 |

At twice the graph price, terms cover 39.6% and 59.4% of the primary edges, but only 29.5% and 43.3% of contact mass. Of edges with counts at least 10, coverage is 11/110 and 1,367/5,221. Of singletons it is 454/1,020 and 17,829/26,336. Residuals retain every remaining count. Unweighted payloads increased 8.17% and 10.11%. At unit prices the equal-sum-only ablation saved 1 and 2,167 bits against graph only, slightly better than the full bank (0 and 2,046). One bit did not change the worm file size. The larger vocabulary did not pay for itself here.

Dense zlib with IDs consumed 4,919 and 141,872 bytes. Compressing the entire graph-only packet including IDs with zlib achieved 3,341 and 99,478 bytes, versus 3,341 and 99,242 for neutral. See each map JSON for LZMA and all intermediate points. Costs assume a shared decoder, with no bill for shipping Python, SAN or the new reader. Gzip sizes of displayed equations are separate from native program costs.

## How the price change works

1. [search.py](search.py) measures co-occurring counts, reduces each pair by the common gain and supplies observed two-port bundles to the original urHASA `learn` routine. It searches addition trees with up to five operators, 5,000 candidate applications and four abstraction rounds on exact polynomial generators. A shared definition for twice one port plus the other reduced the full 11-rule program from 182 to 149 bits, or 171 with length fields. Addition, positive integer gains and the two-sided rank-one family are supplied. The writer synthesises arithmetic bodies. It does not discover the search family.
2. [pack.c](pack.c) finds exact repeated ratios in either orientation. It sorts groups by their initial math cost divided by estimated graph savings, breaks ties deterministically, removes previously claimed cells and recomputes the increments. At least two partners must remain. This approximates set packing. The optimiser minimises wG + M over all resulting prefixes in both directions, including the empty prefix. Raising w cannot increase chosen G on this fixed catalogue, by adding the two optimality inequalities. A different ordering could find a better solution.
3. CGM1 stores N, numeric or NUL-delimited IDs, an orientation bit and a presence flag. For each residual row it sends Elias gamma of degree plus one, a fixed-width combinatorial rank of the occupied positions and gamma counts. For each factor it sends the unordered pair rank, one-based gamma rule index, gamma of support size minus one, partner subset rank and gamma gains. A nonempty section pays for its rule count, writer length, actual encoded writer and number of factors. Decoder inputs supply only the arities. Moving prices 0.25 to 1 to 2 to 1 to 0.25 starting each time from the previous packet alone reproduced the cold programs byte-for-byte.
4. [segments.py](segments.py) partitions all cells with contacts into disjoint pieces of up to two inputs by two outputs. It invokes the native `compile_polynomial` on the graph of every distinct piece with four Horner orders, split search and temperature 4. A cache reuses exact repeats. This is a separate test of the native prices. The whole result uses the sparse search above, not a sum of local code lengths. Local costs omit binding and global wiring. With native wiring cost G and score wG + M the derivative of mean G is minus log(2) times Var(G) divided by temperature. Analytical slopes at 1 were −1,415.57 and −42,179.77 bits per unit price on the two segment catalogues. Centred finite differences agreed within 0.000002 on both aggregate slopes. From price 1 to 2 only 1/963 and 90/23,755 local winning programs changed. The smooth expectation and discrete winner measure different responses.
5. [translate.py](translate.py) calls the original SAN graph reader on each complete operator after native program encode/decode. It independently parses the returned equation into integer coefficients and checks eight seeded bilinear probes. [verify.py](verify.py) also checks the saved files. All 12 packet models and eight whole equations matched all entries including zeros. Seeds 270101 and 270102 drive the integer probes. Results include the original text and code hashes, traces, per-rule codes and physical sizes.

## Controls and limits

[Raw controls](results/controls.json) use PCG64 via NumPy default_rng with [270101, map index, control index, draw]. Map order is worm then fly. Control order is count shuffling then switching. Every one of 99 draws per cell reruns both orientations and price selection. The first draw in each cell was repeated. Count shuffles preserve the entire mask and each sender's multiset of counts. Switches try ten directed partner swaps per edge and preserve both degree sequences and each sender's count multiset. They allow self edges. Mixing to a uniform ensemble is unproved.

The primary statistic was unit-price payload savings. Fly saved 2,046 bits against 1,941.6 on average for shuffled counts (range 1,413–2,297, inclusive plus-one upper P = 0.25), and zero after switching (P = 0.01, Bonferroni P = 0.04 across four). Both worm references and the observed savings were zero (P = 1). These controls support an effect of topology in this coding test. The data do not separate the contribution of weight arrangement from chance at fixed topology. These P values do not apply to the later native code comparisons. Connectivity, location and bilateral symmetry may share causes. No independence between edges, repeated controls or overlapping maps is assumed for a claim about animals. There is no predictive split because the target is the observed finite object. Prediction of missing connections and neuronal function remain open.

**Goal.** Minimise the whole executable with exact coefficient recovery. **Where the search stops.** Only a few greedy factor sets, one family of ratios and simple grouping were tried. **Clues.** Most gain came from grouping within each receiver. Sharing helped at an intermediate pressure in the fly. **Likely unlock.** Reprice overlapping alternatives by their actual incremental native code after grouping and allow backward eviction. Validate any incremental gain on matched nulls with the same enlarged search.

## Reproduce

SAN writer base [a967c68c](https://github.com/jutaipal/self-abstracting-networks/commit/a967c68cb57e6477624ccd043f3e7403d3379f17). [Whole census](https://github.com/jutaipal/self-abstracting-networks/tree/e95acd52cafa2cd903311bf0fd78f054eed6f703/benchmarks/neural_forms/whole) is the source and orientation reference. [Polynomial compiler](../polynomial_graph/README.md) and [urHASA](../urhasa/README.md) are the related frontiers. No changes to the shared engine.

Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and GCC. The pinned archives in [sources.py](sources.py) are [Varshney et al. 2011](https://doi.org/10.1371/journal.pcbi.1001066) via OpenWorm and [Winding et al. 2023](https://doi.org/10.1126/science.add9330) data S1 via brain-networks. Source SHA-256 checks precede parsing. Retain all diagonals, including 27 nonzero self edges in the primary fly matrix. Gap counts include both directions of 514 pairs and three diagonal entries. The fly maps have different ID orders. Use each map's own table.

From the branch root, run with fresh temporary output. The source folder can also be prepopulated with ConnOrdered_040903.mat and S1.zip.

~~~bash
set -eu
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
cd benchmarks/connectome_mdl
nohup gcc -Wall -Wextra -Werror -O3 -fPIC -shared -std=c11 pack.c -o pack.so
nohup python -m unittest -v test_model
for module in run controls translate segments combine
do
  nohup python -u "$module.py" "$work/inputs" "$work/results" > "$work/$module.log" 2>&1
done
nohup python verify.py "$work/inputs" "$work/results" --write-selected
diff -qr results "$work/results"
~~~

For readback alone run `nohup python verify.py "$work/inputs" results`. Compressed bytes can depend on the gzip or zlib version. The brief is reproducible with ReportLab 4.4.10 using `nohup python brief.py` on the committed results.

Seven new tests, 29 existing urHASA tests, 24 polynomial tests and 12 projector functions passed. The main sweep took about 65 seconds after loading, peaking near 400 MiB RSS, the 396 controls 116 seconds, and translating three whole versions of the primary fly took about 16 seconds. CPU timings on a shared host are illustrative. Rerunning ordinary SAN tests does not require the source archives.

[Tests on actual neuronal responses](responses/README.md) compare graph compositions with recorded worm stimulation responses and test timing transfer in larval sensory recordings.
