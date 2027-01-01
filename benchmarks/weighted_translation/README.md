# Can the MDL prices alone turn a neural network into a graph?

[Latest research brief](return_code/Translation_and_storage.pdf) · [Stored codebook and direct comparison](return_code/README.md) · [First experiment](Weighted_translation.pdf) · [Frozen protocol](PROTOCOL.md) · [Numerical summary](results/summary.json) · [Writer](../../san/hasa/weighted_translation.py) · [Reader](../../san/hasa/edge_program.py) · [Regression tests](../../tests/test_weighted_translation.py)

2027-01-01 · SAN `math-graph-rank-splits` · source checkpoints at `a3125e88` · EGP1 and protocol [011d3474](https://github.com/jutaipal/self-abstracting-networks/commit/011d3474ccfdec699002a00e01caa475acc795ef) · first eight sweeps [fb9facd6](https://github.com/jutaipal/self-abstracting-networks/commit/fb9facd656a1a3f410a87e503bddbf96cd94a9ba). J. Taipale proposed single-source price intervention. Codex implemented and tested a finite neural language. The initial 75201 trace informed the two intermediate prices.

## Run a saved network in a few seconds

A local Python 3.12 environment with NumPy is sufficient for the example. No training, external data or API key is needed. From the repository root on `math-graph-rank-splits`, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python3 -m benchmarks.weighted_translation.demo > weighted-demo.log 2>&1
cat weighted-demo.log
```

The [demo](demo.py) starts with a single literal network (seed 75201), calls H-ASA seven times and checks the archived programs only after each decision. Expect 52,412 bytes at the start, 107,407 bytes on the graph and the original 52,412 bytes at the end. The last line starts with `PASS`. To run on a different network see [the API](#one-input-at-a-time). The [full study](#reproduction) adds the digit tests and order controls.

## Which part writes the graph?

The previous [recipient codec](../../san/hasa/recipient_transfer.py) assumes the order B, A, C and the family of Gram predictors. It fits gains at decode time. That work tested transfer in a specified codec. It never called the H-ASA orchestrator. The [polynomial worker](../../san/hasa/polynomial_worker.py) already has an H-ASA route.

The new [experiment](study.py) actually runs `HASAOrchestrator.run(max_cycles=1)` once per price pair. Tier 1 dispatches the only offered specialist, `WeightedTranslationWorker`. Inside Tier 2A, two dynamic programs choose the wiring and representation. Tier 0 judges one proposed program per dispatch using actual bits and the normal search surcharge. The outer harness sets the price schedule. The worker generates the graph. No prompt, pretrained writer, donor model, test observation or direction flag is needed to generate it. This is a dedicated specialist, with no competition between specialists or learned schedule.

The supplied language includes variable input ports, a constant port 1, signs, addition, doubling, power-of-two scaling, dense float32 literals and ReLU. It also retains the source layer widths, input divisor and activation boundaries. It discovers the segmentation, which expressions become graph, which inputs feed each shared sum, their order, all subexpression definitions and the links to the output chains. Fully graph-coded means **no coefficient or bias literals**. It still needs the language and a scale for each block. The mathematical form has implicit matrix indexing. No surcharge is added to compensate for the convenience of that primitive.

## One input at a time

```python
from pathlib import Path
from san.hasa.edge_program import read_program
from san.hasa.weighted_translation import translate

root = Path("benchmarks/weighted_translation/results")
source = (root / "stage0.bin").read_bytes()       # literals only
mixed = translate(source, math_weight=2)
graph = translate(mixed.blob, math_weight=16)
assert graph.math_bits == 0
back = translate(graph.blob, graph_weight=16)     # graph is the only source
assert back.graph_bits == 0 and back.blob == source
assert translate(back.blob, math_weight=16).blob == graph.blob
assert translate(graph.blob).blob == source        # default prices both 1
model = read_program(graph.blob)
# model.logits(X) runs the circuit. model.dense().logits(X) replays float32.
```

The snippet calls the inner compiler directly. For a full dispatch see [dispatch](study.py). A raw `DenseReLU` can replace the initial bytes. The reader and writer are opt-in modules. No existing API, model or default changed. [stage3.bin](results/stage3.bin) works without any earlier stage. One unit test starts from a separately constructed executable graph of 2(x − y) + 1. That conversion uses no encoder provenance. General graph recovery means semantic equivalence within EGP1. The byte identity claim concerns this compiler's own canonical outputs.

## Why pressure works

Write $C(P)=H+w_G G(P)+w_M M(P)$, where $H$ is fixed per network. The physical bill is always $H+G+M$. For a common finite set of equivalent programs at fixed $w_G>0$, let $P_a$ and $P_b$ minimize the score for $0≤a<b$ as math prices. Adding the two optimality inequalities gives $(b-a)(M(P_b)-M(P_a))≤0$. Substitution gives $G(P_b)≥G(P_a)$. This is a non-strict result. A missing alternative, a tie or a small price change can leave the same program in place. Equal prices give the shortest EGP1 program. Repeating a cycle cannot beat a global optimum over the same catalogue. This concerns a two-part code, independent of learning or prediction quality.

Every finite float32 coefficient, including a bias, is an exact signed sum of powers of two. Let $v_{po}$ be the vector of signed incidence digits on a group of input ports for power $p$ and output $o$. Use a shared sum for each observed vector, then double and add the relevant sums from the highest to the lowest power and apply the common power of two. This equals the original affine map over the reals. Recursing through ReLU preserves the function. The reader reconstructs coefficients by propagating signed basis vectors. It never needs the original model. The second interpreter executes actual sums on feature values, with a different floating-point evaluation order.

For a group of at most five ports, one insertion order induces a prefix tree of reusable signed sums. If port $j$ is last on subset $S$, the additional definitions are exactly the distinct restrictions $v_{po}|_S$ with digit $v_{po,j}≠0$. A zero digit just reuses the parent. Therefore

$$D(S)=\min_{j\in S}\left[D(S\setminus\{j\})+|\{v_{po}|_S:v_{po,j}\ne0\}|\right],\quad D(\varnothing)=0.$$

This supplies the cheapest permitted order for each window. A second shortest-path calculation on the ordered input boundaries tries every contiguous literal run up to 127 ports and every graph run up to five. It includes the constant port at the end. Costs add because no references cross window boundaries. The solver compares prices as exact integer ratios of the supplied finite floats. Ties prefer shorter bytes, fewer graph bytes and then an earlier predecessor. Independent brute force enumerates partitions, representations and all orders on three small matrices at five prices. A different grouping, signed-digit expansion, shared definition between groups or arbitrary DAG can be shorter. Global optimality is restricted to this grammar.

## Complete encoding

All multibyte fields are little-endian. The fixed header is ASCII EGP1, unsigned 32-bit divisor, 16-bit input count and 8-bit layer count. Each layer starts with its 16-bit output count. Segment widths determine when to stop. The charge is 17 fixed bytes for these three-layer networks.

- A literal run has one width byte and four bytes per float32. A graph run sets the high bit of the width byte, then stores the lowest power (signed 16-bit), span (unsigned 16-bit), definition count (one byte), every definition (one byte for an earlier parent and one signed byte for the port) and an unsigned one-byte root for every power and output. Zero denotes the empty sum. No free dictionary, selector, alignment, residual, zero padding, hidden payload or training data. The ordering is expressed by the edges.
- Price assignment treats a signed port address as an oriented edge and charges the graph block scale to graph. A different division of instructions between the two languages would change the switching prices. Raw byte comparisons remain meaningful. Only a grammar with omitted unused planes at both ends and the stated prefix construction is searched.
- The pilot accepts finite float32 networks of at most 100,000 coefficients per layer, rejects negative zero and uses the existing divisor convention. The exponent range supports subnormals. The decoder checks lengths, parent direction, repeated ports, root IDs, signs and significand span. Bit-exact dense recovery is stronger than class agreement on the tested inputs. The direct interpreter can round differently near a decision boundary.

## Related threads

[urHASA](https://github.com/jutaipal/self-abstracting-networks/blob/144b905a8f027f2018bbc97078a32ed73a743e00/benchmarks/urhasa/README.md) learned operation translations on finite tasks and checked 72 polynomial graph round trips. [Composition duality](https://github.com/jutaipal/self-abstracting-networks/blob/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality/README.md) distinguishes observable recovery from recipe recovery. [Generative graph writer](https://github.com/jutaipal/self-abstracting-networks/blob/3b4c2262018437f2a6aa8430db65b3af9d6732f2/benchmarks/generative_graph_writer/README.md) separates supplied operations from learned graph edits. These motivated cold start, independent execution and the explicit division of labour. This run did not import an urHASA rule learner. Arithmetic identities and place values were supplied.

## Results and audit

[All checkpoints and audits](results/) · [Frozen code and numerical outputs](https://github.com/jutaipal/self-abstracting-networks/commit/93368067c213ba607b17431e369f623e6d007d16). Each named file `<seed>.json.gz` contains the actual gate decisions, SHA-256 hashes, segment counts, root usage, per-stage metrics and class-change indices. The source archives and split manifests come from [recipient transfer](../recipient_transfer/README.md). No fit was repeated, and no approximate weight grid was needed.

| Graph weight | Math weight | Graph-coded coefficients | Mean graph bits | Mean math bits | Mean total bytes |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0% | 0 | 419,160 | 52,412 |
| 1 | 2 | 59.45% | 478,685.3 | 170,080.7 | 81,112.75 |
| 1 | 2.5 | 93.48% | 783,570 | 27,358.7 | 101,383.08 |
| 1 | 16 | 100% | 859,956 | 0 | 107,511.50 |
| 16 | 1 | 0% | 0 | 419,160 | 52,412 |
| 1 | 16 | 100% | 859,956 | 0 | 107,511.50 |
| 1 | 1 | 0% | 0 | 419,160 | 52,412 |

Each row also carries 136 fixed bits. Graph share is a count of coefficient positions including biases, independent of the coding price. The 24 trained networks all reached genuinely mixed solutions at both intermediate prices. All 24 passed cold direct conversion, unchanged prices, recovery of the original literal program, repeated graph construction and neutral reset. The independently repeated run for 75201 matched its full compressed record and four archived programs byte for byte. Six new tests passed alongside 72 prior local checks. This is the local graph and neural suite, not the whole SAN repository.

| Digits, 24 recipients | Accuracy on both paths | Changes | Largest logit error vs float32 | Mean original NLL | Mean direct graph NLL |
|---|---:|---:|---:|---:|---:|
| Ordinary | 88.4804% | 0 / 8,568 | 6.68 × 10⁻⁶ or less | 0.544948051 | 0.544948048 |
| Shift one pixel left | 40.5579% | 0 / 8,568 | 5.54 × 10⁻⁶ or less | 3.464904953 | 3.464904933 |

The worst absolute error against independent dense float64 was below 1.25 × 10⁻¹⁴. Direct output differences come from rounding. The worst per-model increase in mean negative log likelihood across the two graph-only comparisons was below 1.44 × 10⁻⁷. The decoded float32 path matched all original logit bytes. Both intermediate solutions preserved every tested decision too. Shifting a digit can change its interpretation, so the shifted comparison measures agreement with the source under stress. The source itself performs poorly after shifting.

Training seeds 75201–75208 and 76201–76208 reuse the same test rows. Seeds 77201–77208 exchange earlier fitting and evaluation examples as specified by the prior split. These are 24 networks measuring the same task with two overlapping data splits. Each supplies 357 ordinary examples and a deterministic shift of each. No class labels or test inputs are used by the writer. This is an engineering replay, with no claim of independent task replication or generalisation to a new architecture. Four random-label networks (78201–78204) also round-tripped with zero changed decisions and only 12.25% ordinary accuracy. They reached 62.91% and 94.08% graph share at the two intermediate settings. Successful conversion does not imply a meaningful learned feature.

**Gate sensitivity.** The synthetic audit predicts logit zero by exact parameter reconstruction on 16 unused train, 256 screen and 65,536 confirmation draws from a uniform [0,16) pixel distribution. The same probes (seed 981031) are reused for all interventions. This evaluates fidelity against the network, with no labels to infer or fit. The normal gate charges actual structure and 19.63 search bits for 10,148 transition evaluations on each fresh mission. It accepted 168/168 trained sweeps at this probe count and 0/24 identical graph programs with only the first 256 confirm probes. The number of synthetic targets controls whether their residual-code gain repays the model. Generating extra probes cannot substantiate a statistical discovery. The independent circuit execution, exact coefficient comparisons and unweighted byte measurements carry the substantive evidence.

**Definition ablation.** The graph-only programs averaged 7,943 shared sum nodes and 68,383 nonzero root calls, including 29,437 pointing to sums at depth three or more. Holding the chosen partition fixed, inserting ports in natural order needs 7,992.08 definitions. The optimized order saves 98.17 bytes. This is a within-graph gain. It does not address the much larger cost of emitting 91,317 root slots per network, including empty positions.

**Order controls.** [controls.py](controls.py) preserves complete computations by permuting hidden units with their matching rows, columns and biases. A second comparison also permutes the pixel order with its input weights. In each of 19 draws (99301–99319), the same pixel permutation applies to the whole panel and hidden permutations are paired within recipient. Relabellings were verified against the original calculation on 64 vectors, seed 99500. Each reordering gets the same writer and its full graph, excluding a permutation transmission cost because these are tests of order dependence. For means B of actual bytes over the same 24 networks, use $(1+\#\{B_{shuffle}≤B_{real}\})/20$ and Bonferroni over both comparisons. The original mean of 107,511.50 bytes compared with 107,472.76 bytes after hidden relabelling (p = 0.85) and 107,511.74 after both (p = 0.55). Both adjusted values are 1. These small randomisation ranks are descriptive, especially because raw pixel order need not be exchangeable. They give no evidence of a saving attributable to the original ordering.

**Full bill.** SNR1 is the prior exact neural archive including its best available lossless compressor. As one concrete description of the incremental decoder, charge [reader.bin](results/reader.bin), the length-prefixed, level-9 zlib-compressed EGP1 reader source (2,188 bytes) once, treating the existing Python, NumPy and SNR1 runtime as shared. For the same 24 models the SNR1 baseline needs 1,071,695 bytes. EGP1 literals need 1,260,076 bytes with the reader, graph-only 2,582,464. Model counts and order are assumed known to both sides, and no search software is required to interpret EGP1. A different decoder code or secondary compression can change this comparison. The loss is already large with the reader free.

## Reproduction

Use Python with NumPy, SciPy, scikit-learn and ReportLab from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_weighted_translation.py'
nohup python3 -m benchmarks.weighted_translation.study "$out"
nohup python3 -m benchmarks.weighted_translation.controls "$out"
nohup python3 -m benchmarks.weighted_translation.summarize "$out"
nohup cmp "$out/summary.json" benchmarks/weighted_translation/results/summary.json
nohup python3 benchmarks/weighted_translation/brief.py
```

For a quick repeat add `--one` after the output directory of the first study command, then compare `75201.json.gz` and the four stage binaries. Stop before summarization for a one-case run. BLAS and compression library versions can affect hashes. The PDF uses the checked-in summary.

## What remains open

- **Goal.** Obtain net compression by carrying discoveries through an excursion to graph and back.
- **Where I stopped.** The fixed grammar loses on physical size for these float32 networks. Exhaustive re-pricing alone cannot improve the neutral optimum. Ordering evidence is negative. The architecture, dyadic primitive language and finite grammar are supplied. Reusable sums persist in an executable graph, with no learned vocabulary retained across calls.
- **Clues.** Root addresses dominate the cost. Mixed forms appear well before full conversion. Repeated subgraphs occur even with random labels. A short repeated pattern needs a stronger test than recurrence.
- **Likely unlock.** Carry only candidate operations or factorisations across cycles, charge definitions, calls, alignment and any residual, then test on untouched architectures against a matched cold search and a strong local code. An independently verified gain after resetting both weights to one would separate learning from a reversible price change.
