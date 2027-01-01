# Executable connectome equations

The portable export has two independent evaluation paths. One reads the observed graph. The other executes calls, sums and integer multipliers in the translated model. They agree for the same input state. No network access or SAN installation is required. Use Python 3 with NumPy. Run from the extracted folder.

~~~python
from model import Connectome
import numpy as np

m = Connectome("fly")
x = np.zeros(m.n, dtype=np.int64)
x[m.index["29"]] = 3
y = m.evaluate(x)
print(y[m.index["4230749"]], y[m.index["7802210"]])  # 6 6
np.testing.assert_array_equal(y, x @ m.adjacency())

# Compare two explicit assumptions about the propagation of an impulse.
for rule in ("receiver", "sender"):
    seq = np.stack(list(m.impulse("3958234", steps=8, scheme=rule)))
    print(rule, seq[:, m.index["6125806"]])
~~~

To verify every basis input in all five programs and test eight signed probes, run the following in a shell. Use small integers to avoid integer overflow. Real-valued inputs introduce the usual floating-point rounding.

~~~bash
nohup python -u model.py > verify.log 2>&1
cat verify.log
~~~

| Name | Meaning |
|---|---|
| fly | Larval Drosophila S1 axon to dendrite |
| all | Same larval preparation, S1 all compartments |
| worm | C. elegans chemical contacts |
| worm_mixed | Same chemical matrix under twice the graph price. Use this for f0, f22, f42 and f46 in the guide |
| gap | C. elegans symmetric gap-junction adjacency |

IDs are strings. Preserve each map's order. Input shape may be (n,) or (..., n). Each graph has sender rows and receiver columns, so row batches use x @ W. A zero means no listed contact. Numeric calculations do not assign neurotransmitter sign or infer activity. For the electrical map, the adjacency sum is only the partner contribution. A uniform conductance current also needs the receiving cell's own voltage and a conductance coefficient. The two fly views overlap. Do not add them.

## Inside the files

Each compressed JSON contains the ordered ids, classes, observed incoming adjacency lists, terms, executable blocks and equations. All indices are zero-based. Classes are triples of class, side and original source annotation. S1 names can refer to a pair. An unmatched ID remains in the matrix. A term is a pair of lists of (index, coefficient) entries. Its first list forms an input subtotal and its second distributes it to targets. Term names are local to the model. The fly term named f7 is m.terms[7]. The graph stores all contacts, including those represented in terms.

The program evaluates equations in order. Each row sums invocations, each written as a body index and a list of argument indices. A port below n refers to an input. Later indices refer to computed subtotals. The final n rows give the outputs. Each body contains zero or more callable definitions followed by its main expression. Each definition or expression provides a root index and a list of node instructions. A call can only refer to an earlier definition in that body. See the short interpreter in model.py. This human-readable export deliberately includes both representations. Its file size is unrelated to the MDL scores.

The results folder contains a cell-class table, all 1,262 fly term edits, minimum walk lengths, the 652-link approximation, the two class-preserving nulls and 39 paired placement shuffles per example. Sensitivities are dimensionless fractions. Multiply by 100 for percentages. The receiver and sender suffixes refer to the two fixed normalisations in the guide. The terms in approximate.csv count two links per row. Full details and saved control parameters are in the accompanying methods.

Data from Winding et al., Science (2023), https://doi.org/10.1126/science.add9330 and Varshney et al., PLOS Computational Biology (2011), https://doi.org/10.1371/journal.pcbi.1001066. Original matrix sources and checksums are recorded at https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl . This analysis describes matrices. Results are conditional on the representation, the selected endpoints and the dynamics.
