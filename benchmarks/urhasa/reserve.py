"""Exploratory replay of the same tasks after observing a failure at four inputs."""
from itertools import product
from pathlib import Path
import json
import sys

from san.hasa.urhasa import Writer, learn
from .cases import NAND, NOR, SEEDS, functions, grouped
from .transfer4 import read_once


def run():
    data = []
    ids = read_once()
    test = functions(ids, arity=4)
    rows = list(product((0, 1), repeat=4))
    for seed, target in product(SEEDS, (NAND, NOR)):
        train, _, _ = grouped(seed)
        w = learn(functions(train), target, rounds=3, max_ops=3, budget=4000)
        prev = Path(__file__).with_name("results") / f"four_{target.name}_{seed}.json"
        raw = json.loads(prev.read_text())
        for cap in (3, 12):
            choice = raw["choices"][str(cap)]["stage"]
            guard = w.rewind(choice).guarded_transfer(test, max_ops=cap,
                                                     budget=1200, native_reserve=600)
            baseline = learn(test, target, max_ops=cap, rounds=0, budget=600)
            assert set(guard.missing) <= set(baseline.missing)
            assert guard.history[-1].attempts <= 1200
            assert guard.program == Writer.decode(guard.encode(), test, target).program
            solved = []
            for k, rule in zip(ids, guard.program.rules):
                if rule is None:
                    continue
                expr = guard.write((f"f{k}", 0, 1, 2, 3))
                assert sum(target.evaluate(expr, *x) << j for j, x in enumerate(rows)) == k
                solved.append(k)
            before = raw["results"][str(cap)]["counts"][-1]
            print(seed, target.name, cap, before, len(solved), flush=True)
            data.append(dict(seed=seed, target=target.name, cap=cap, stage=choice,
                             floor=len(ids)-len(baseline.missing), unguarded=before,
                             ids=solved, attempts=guard.history[-1].attempts, code=guard.encode()))
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results")
    out.mkdir(exist_ok=True, parents=True)
    (out / "reserve.json").write_text(json.dumps(run(), sort_keys=True, separators=(",", ":"))+"\n")
