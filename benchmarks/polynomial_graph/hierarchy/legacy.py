"""Record repeated recompilation with and without a price shift."""
import json
import sys
from pathlib import Path

from san.hasa import compile_polynomial, expand_polynomial
from benchmarks.polynomial_graph.benchmark import cases


def probe(poly, inputs, name, language, weights):
    g = poly
    rows = []
    for w in weights:
        r = compile_polynomial(g, inputs, language=language, graph_weight=w)
        g = r.graph
        if expand_polynomial(g) != poly:
            raise ArithmeticError("polynomial drift")
        rows.append([w, r.chosen.method, r.chosen.bits, r.code])
    return dict(name=name, language=language, rows=rows)


if __name__ == "__main__":
    out = []
    for lang in ("native", "core", "learn", "hierarchy"):
        for schedule in ([1]*6, [1, .125, 1, .125, 1, .125]):
            out.append(probe({(1,0):3,(1,1):15}, 2, "crossover", lang, schedule))
        for seed in range(70101,70109):
            p = next(p for c,p,_ in cases(seed) if c == "sparse")
            out.append(probe(p, 4, f"sparse_{seed}", lang, [1]*4))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+"\n")
