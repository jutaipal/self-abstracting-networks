# Does keeping a learned code after translation help?

[Four-page research brief](Translation_and_storage.pdf) · [Original neural translation](../README.md) · [Protocol](PROTOCOL.md) · [Per-level and null results](results/summary.json) · [Reader](../../../san/hasa/prefix_reader.py) · [Encoder](../../../san/hasa/prefix_return.py) · [Tests](../../../tests/test_prefix_return.py)

**The retained book saved 27,397 bytes versus the existing exact archive across 24 models, including a new decoder. Extracting the same patterns directly from float32 generated exactly the same bytes.** The book carries a useful frequency distribution. This experiment gives no evidence that the graph detour was necessary to learn it or that it recovered a new computational primitive.

2027-01-01 · `math-graph-rank-splits` · translation and checks at `af5957cf` · protocol and demo [0fffe600](https://github.com/jutaipal/self-abstracting-networks/commit/0fffe600730311b9c9a53746d8a8b3e493685540) · codec, frozen book and runner [54421154](https://github.com/jutaipal/self-abstracting-networks/commit/544211544a1e4765f7c1872a320afcad61ef63c8). User concept, J. Taipale. Implementation and analysis, Codex, GPT-6. Same prior seeds and checkpoints. This exploratory follow-up has no new task test set.

## Unweighted cost

The decoder is measured once for each collection. All reported model bills include every weight, bias, dimension, divisor, codebook, length, escape, residual, sign and padding bit. The decoder extension is its actual zlib-compressed source with a 4-byte length prefix, 1,304 bytes. Python, NumPy and the existing SNR1 reader runtime are shared. We assume a known collection of models in order. SNR1 is credited with the exact sum of its existing archive sizes, without any extra external indexing. Encoder-side search time and the optional graph construction are outside transmission cost.

| Route | Model bytes | Additional decoder | Total bytes | Difference vs existing |
|---|---:|---:|---:|---:|
| Original SNR1 archive | 1,071,695 | 0 | 1,071,695 | 0 |
| Best separate book for each network | 1,046,417 | 1,304 | 1,047,721 | −23,974 |
| Donor book after the graph pass | 1,042,994 | 1,304 | 1,044,298 | −27,397 |
| Same donor book directly from float32 | 1,042,994 | 1,304 | 1,044,298 | −27,397 |
| Best single book fitted to the whole recipient collection | 1,042,828 | 1,304 | 1,044,132 | −27,563 |

The donor book saves 3,423 bytes versus separate books but costs 166 bytes more than learning once from the whole collection. This is a comparison to one repository baseline, with no claim of best general lossless compression. A collection can amortise a reader and a dictionary. Savings are not guaranteed for one network. The model files below each contain a complete book for independent use. The joint total above is built afresh with one book for all 24. Concatenating the three eight-network files repeats the 213-byte book twice.

| Standalone panel | Earlier archive | Frozen book plus reader | Saving |
|---|---:|---:|---:|
| [Original](results/original.bin) | 357,177 | 349,087 | 8,090 |
| [Repeat](results/repeat.bin) | 357,204 | 349,140 | 8,064 |
| [Exchanged](results/exchanged.bin) | 357,314 | 349,105 | 8,209 |
| [Random labels](results/random_labels.bin) | 178,548 | 175,555 | 2,993 |

## What was learned

[run.py](run.py) calls the same H-ASA orchestrator with prices (graph 1, math 16) for four previously trained donors and 28 recipients. The proposals use the old classifier fidelity audit. Recipient graph hashes must match the first study. The extra frequency coder is a separate, optional postprocessor. It never changes H-ASA’s gate or prices. At the neutral return the output is a complete executable dense ReLU model after decoding.

For each signed port, follow all edges contributing to an output. If the active binary powers are $P$ with common sign $s$, the recovered coefficient is $s\sum_{p\in P}2^p$. For a nonzero normal coefficient, $\max P$ fixes its exponent, and the next occupied planes fix the leading fraction bits. Zero and subnormal values use the minimum scale with no implicit leading one. For every finite supported coefficient the resulting words equal the original IEEE float32 words. This implies an exact negative control. A deterministic coder using just these patterns must give the same result on the original words, even when its dictionary transfers between independently fitted networks.

The optional PFX1 format learns a canonical Huffman code on the exponent plus the next b fraction bits, keeping the sign and remaining 23−b bits exactly. The patterns nest with increasing b. Each level can refine a previous pattern into two children. No new activation, wiring law or operation is learned. One frequency book survives across models. The graph is unnecessary for the direct implementation. There is no dictionary of hidden-unit alignments and no external residual stream.

- Train only on seeds 75101–75104. For each b, hold out one donor, learn the frequency table on the other three, sum the four held-out body lengths and add the mean of the four book lengths. Refit on the four donors at the minimizing depth. [Frozen entries and gates](results/frozen.json.gz) were written before scoring recipients.
- Sum over all output matrices, each in row-major order with its bias appended as a constant port. Pool powers over all positions. A binary Huffman tree uses ascending weight and lexicographically ordered leaf tuples to break ties. Reserve a unit-count escape. Assign codewords in order of length and then numerical symbol. All missing patterns are transmitted literally.
- The reader accepts a little-endian PFX1 header, 16-bit model count, one-byte refinement and a 16-bit entry count. Each entry uses a 16-bit symbol and 8-bit length. A model starts with a 32-bit divisor, byte layer count, 16-bit widths and a 32-bit head bit count. Write code bits breadth first, retaining the relative order of active coefficients within each depth. Pack escaped symbols and signed tails independently with zero padding. The decoder needs no graph module, fit data or donor weights.

| Refinement b | Leave-one-donor-out score, bytes | Frozen, 24 models | Fitted to 24 models |
|---:|---:|---:|---:|
| 0 | 174,460.25 | 1,046,409 | 1,046,340 |
| 1 | 174,180.50 | 1,044,459 | 1,044,191 |
| **2** | **174,040.75** | **1,042,994** | 1,042,980 |
| 3 | 174,178.00 | 1,042,893 | 1,042,828 |
| 4 | 174,481.25 | 1,043,317 | 1,043,112 |

The donor choice stays at two even though level three would have saved 101 more bytes on the full recipient set. The pooled comparator can inspect the collection being encoded. Its chosen depth and full book are part of the transmission. It represents a storage competitor, not an independent transfer test.

## Falsification and leakage checks

All 24 trained networks' weights and biases and all 8,568 original and 8,568 shifted logit vectors were recovered bit for bit. The four permuted-label networks also replayed exactly. [Per-model graph, source and logit digests](results/checks.json.gz) and [the decoder charge](results/decoder.bin) are archived. There are two overlapping data splits across the three trained panels. Seed replication does not create independent images. No test label is used in learning the code. The earlier run inspected the same models. This is a reused engineering benchmark, with no claim of new predictive power.

For each of 99 draws (63001–63099), reassign codewords within each exponent among symbols in the book. Keep escape, unseen symbols, shape, the full set of code lengths and book bytes unchanged in size. Use one mapping across all recipients. The primary statistic is total bytes. The observed 1,042,994 is smaller than all 99 null totals (mean 1,047,830.14, minimum 1,043,436). The one-sided randomisation rank is 0.01 including the observed case. The first and last nulls are serialized and decoded to check the length oracle. Random-label fits show the same rank, so this diagnoses a useful numerical frequency distribution. Arbitrary coefficient shuffles leave aggregate frequencies unchanged. No evidence here identifies task-specific operations.

**Disproven for this code.** The hypothesis of additional coding power from graph translation fails by the identity above. Another failure is expecting the frozen book to beat the pooled recipient book. **Open goal.** Find reuse that survives a strong direct comparator. **Where we stopped.** This family loses all cross-port relations during normalization. **Clue.** The signed sums still contain joint structure before flattening. **Next discriminating test.** Learn conditional patterns across two or more port paths and charge the binding. Compare with directly computed co-occurrences under an identical search budget, randomized labels, and a new architecture.

## Use and verification

From the repository root, read a saved panel with NumPy and the existing SAN runtime.

```python
from pathlib import Path
from san.hasa.prefix_reader import decode_collection
folder = Path("benchmarks/weighted_translation/return_code/results")
models = decode_collection((folder / "original.bin").read_bytes())
assert len(models) == 8
```

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 on x86-64 CPU were used. ReportLab and Poppler are only needed for the PDF and its visual inspection. Full reproduction uses the saved checkpoints.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup python3 -m unittest discover -s tests -p 'test_prefix_return.py'
nohup python3 -m benchmarks.weighted_translation.return_code.run "$out"
for path in "$out"/*; do
  cmp "$path" "benchmarks/weighted_translation/return_code/results/$(basename "$path")"
done
```

The initial isolated copy contained only seed 75201’s audit among the original eight. It stopped at missing 75202.json.gz. Adding the seven existing records completed the input set without a code change. Do not omit the prior study’s records when selecting a partial checkout.

The isolated replay reproduced all eight result files byte for byte. The local neural and graph regression run passed 81 checks, including three new codec tests and the six translation tests. The check is scoped to these modules. To rebuild the PDF from the checked records, run `nohup python3 -m benchmarks.weighted_translation.return_code.report` from the repository root. An optional output path selects the standalone edition with a command-line guide.
