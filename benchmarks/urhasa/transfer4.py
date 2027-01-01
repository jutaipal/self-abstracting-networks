"""Predeclared change of arity. Score the same new family under each frozen vocabulary."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import sys

from san.hasa.urhasa import Writer, learn
from .cases import NAND, NOR, SEEDS, functions, grouped


def read_once():
    rows = list(product((0, 1), repeat=4))

    @lru_cache(maxsize=None)
    def masks(inputs):
        if len(inputs) == 1:
            i = inputs[0]
            mask = sum(x[i] << j for j, x in enumerate(rows))
            return {mask, 65535-mask}
        values = set()
        for cut in range(1, 1 << len(inputs)):
            if cut % 2 == 0 or cut == (1 << len(inputs))-1:
                continue
            left = tuple(v for i, v in enumerate(inputs) if (cut >> i) & 1)
            right = tuple(v for v in inputs if v not in left)
            for a, b in product(masks(left), masks(right)):
                values.update((a & b, a | b))
        return values

    ids = sorted(masks(tuple(range(4))))
    for k in ids:
        assert all(any(((k >> j) ^ (k >> (j ^ (1 << bit)))) & 1 for j in range(16))
                   for bit in range(4))
    return ids


def run(seed, target):
    train, valid, _ = grouped(seed)
    w = learn(functions(train), target, rounds=3, max_ops=3, budget=4000)
    val = functions(valid)
    choices = {}
    for cap in (3, 12):
        selected, scores = w.select(val, max_ops=cap, budget=1200)
        choices[cap] = dict(stage=len(selected.history)-1, scores=scores)

    ids = read_once()
    test = functions(ids, arity=4)
    rows = list(product((0, 1), repeat=4))
    by_cap = {}
    for cap in choices:
        stages = [0, choices[3]["stage"], choices[cap]["stage"]]
        cases = {}
        for i in sorted(set(stages)):
            trial = w.rewind(i).transfer(test, max_ops=cap, budget=1200)
            check = Writer.decode(trial.encode(), test, target)
            assert trial.program == check.program
            solved = []
            for k, rule in zip(ids, trial.program.rules):
                if rule is None:
                    continue
                t = trial.write((f"f{k}", 0, 1, 2, 3))
                assert sum(target.evaluate(t, *x) << j for j, x in enumerate(rows)) == k
                solved.append(k)
            cases[i] = dict(ids=solved, code=trial.encode(), attempts=trial.history[-1].attempts)
        counts = [len(cases[i]["ids"]) for i in stages]
        print(seed, target.name, cap, "of", len(ids), stages, counts, flush=True)
        by_cap[cap] = dict(stages=stages, counts=counts, cases=cases)
    return dict(choices=choices, results=by_cap, seed=seed, target=target.name, total=len(ids))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results")
    out.mkdir(exist_ok=True, parents=True)
    for seed, target in product(SEEDS, (NAND, NOR)):
        result = run(seed, target)
        (out / f"four_{target.name}_{seed}.json").write_text(
            json.dumps(result, sort_keys=True, separators=(",", ":"))+"\n")
