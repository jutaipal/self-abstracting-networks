"""Secondary analysis. Same 40 cases, translated to a common basis with paid definitions."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from san.hasa import compile_polynomial, expand_polynomial, interpolate_grid
from san.hasa.polynomial_graph import decode_written
from san.hasa.polynomial_library import library_options

HERE = Path(__file__).parent


def audit():
    with gzip.open(HERE/"raw.json.gz", "rt") as f:
        rows = json.load(f)
    out = []
    for row in rows:
        poly = interpolate_grid((3,)*4, row["values"])
        record = dict(seed=row["seed"], case=row["case"])
        for language in ("core", "learn"):
            result = compile_polynomial(poly, 4, language=language)
            costs = {name: item.bits for name, item in result.best_by_method.items()}
            m = result.chosen
            record[language] = dict(bits=m.bits, definition=m.definition_bits, calls=m.calls,
                                    wiring=m.graph_bits, math=m.math_bits,
                                    selected=m.method, methods=costs, code=result.code,
                                    baseline=min(costs[k] for k in ("direct","horner","horner_content")))
            assert m.graph_bits+m.math_bits == len(result.code)
            for code in result.codes_by_method.values():
                assert expand_polynomial(decode_written(code, language)) == poly
            if language == "core":
                # Audit every candidate definition for this winning lower-level graph,
                # even if it would not have been selected.
                checked = 0
                for code, g, m, _, _ in library_options(result.graph, include_singletons=True):
                    assert len(code) == g+m
                    assert expand_polynomial(decode_written(code, "learn")) == poly
                    checked += 1
                record["checked"] = checked
        assert record["learn"]["bits"] <= record["core"]["bits"]
        out.append(record)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    rows = audit()
    print(Counter(row["case"] for row in rows))
    Path(sys.argv[1]).write_text(json.dumps(rows, sort_keys=True, indent=1)+"\n")
