"""Exploratory follow-up. Seed 73559 exposed one further first-pass saving."""
from random import Random
from pathlib import Path
import json
import sys

from san.hasa import compile_polynomial, expand_polynomial


def check(seed):
    rng = Random(seed)
    d = rng.choice([2,3,4])
    coeffs = [(j, rng.choice([1,2,-3,4,7])) for j in rng.sample(range(1,7),3)]
    p = {tuple(j if k == i else 0 for k in range(d)): v
         for j,v in coeffs for i in range(d)}
    obj, words = p, []
    for _ in range(5):
        result = compile_polynomial(obj, max_orders=1, search_splits=False, language="learn")
        obj = result.graph
        if expand_polynomial(obj) != p:
            raise ArithmeticError("coefficient mismatch")
        words.append(result.code)
    return dict(seed=seed, d=d, coefficients=coeffs, sizes=list(map(len,words)),
                stable=len(set(words)) == 1, words=list(dict.fromkeys(words)))


if __name__ == "__main__":
    rows = [check(seed) for seed in range(73500,73560)]
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=1)+"\n")
    print(sum(r["stable"] for r in rows), "of", len(rows), "stable")
