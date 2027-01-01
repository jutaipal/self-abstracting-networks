"""Run via python3 -m benchmarks.urhasa.run [directory]. Only timings are nondeterministic."""
import json
import platform
import resource
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

from san.hasa import PolynomialGraphWorker, compile_polynomial, expand_polynomial
from san.hasa.polynomial_codec import encode_program
from san.hasa.urhasa import Language, Op, UrHASA, Writer, learn
from san.hasa.urhasa.arithmetic import ARITHMETIC, POLAR, BoundTerm, generators
from .cases import IMPLICATION, LATTICE, NAND, NOR, SEEDS, functions, grids, grouped, score


def record(w):
    bits = w.encode()
    check = Writer.decode(bits, w.source, w.target, symbols=w.symbols)
    assert check.program == w.program
    return dict(bits=bits, rules=w.rules, definitions=w.program.definitions,
                trace=[dict(bits=s.bits, folded=s.folded_bits, attempts=s.attempts,
                            exhausted=s.exhausted, candidates=s.patterns,
                            solved=len(s.program.rules)-s.program.rules.count(None))
                       for s in w.history])


def replay(left, right):
    pair = UrHASA.fit(left, right, max_ops=5).require_total()
    rows = list(product(range(left.size), repeat=3))
    result = []
    for w, inverse in ((pair.forward, pair.backward), (pair.backward, pair.forward)):
        n = 0
        for a, b in product(w.source.ops, repeat=2):
            inner = (b.name, *range(b.arity))
            t = (a.name, inner, *range(2, a.arity+1))
            emitted = w.write(t)
            restored = inverse.write(emitted)
            for x in rows:
                z = w.source.evaluate(t, *x)
                assert z == w.target.evaluate(emitted, *x) == w.source.evaluate(restored, *x)
                n += 1
        result.append(dict(source=w.source.name, cases=n, writer=record(w)))
    return result


def transfer(seed, target):
    train, validation, test = grouped(seed)
    t0 = perf_counter()
    w = learn(functions(train), target, rounds=3, max_ops=3, budget=4000)
    times = dict(fit=perf_counter()-t0)
    saved = record(w)
    valid = []
    for i in range(len(w.history)):
        v = w.rewind(i).transfer(functions(validation), max_ops=3, budget=1200)
        valid.append([len(v.missing), len(v.encode()), i])
    index = min(valid)[-1]
    records = {}
    for cap, label in ((3, "short"), (12, "long")):
        for step, arm in ((0, "base"), (index, "learned")):
            key = f"{label}_{arm}"
            source = functions(test)
            frozen = w.rewind(step)
            start = perf_counter()
            test_writer = frozen.transfer(source, max_ops=cap, budget=1200)
            times[key] = perf_counter()-start
            state = record(test_writer)
            assert test_writer.program.definitions == frozen.program.definitions
            records[key] = dict(code=state["bits"], trace=state["trace"],
                                **score(test_writer, test, seed))
    return dict(seed=seed, target=target.name, train=train, validation=validation, test=test,
                discovery=saved, validation_ranking=valid, stage=index, arms=records), times


def arithmetic():
    bridge = UrHASA.fit(ARITHMETIC, POLAR, symbols=generators, max_ops=5, budget=60000)
    bridge.require_total()
    worker = PolynomialGraphWorker((2, 2), language="native")
    all_grids = []
    for seed in SEEDS:
        for y in grids(seed):
            start = worker.write_graph(list(product((0, 1), repeat=2)), y)
            graph = start.graph
            expected = expand_polynomial(graph)
            passes = []
            for _ in range(2):
                term = BoundTerm.from_graph(graph).translate(bridge.forward)
                naive = term.translate(bridge.backward).to_graph()
                assert expand_polynomial(naive) == expected
                restored = compile_polynomial(naive)
                assert expand_polynomial(restored.graph) == expected
                passes.append([len(encode_program(graph)), len(encode_program(naive)),
                               len(restored.code), restored.code == start.code])
                graph = restored.graph
            all_grids.append(dict(seed=seed, y=y, passes=passes))
    assert len(set(tuple(r["y"]) for r in all_grids)) == len(all_grids)
    return dict(writers=list(map(record, (bridge.forward, bridge.backward))), rows=all_grids)


def main(out):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    out.mkdir(exist_ok=True, parents=True)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n")

    start = perf_counter()
    meet = Language.finite("meet", (0, 1), (Op("and", 2, min),))
    neg = Language.finite("neg", (0, 1), (Op("not", 1, lambda x: 1-x),))
    failed = learn(neg, meet)
    assert failed.missing == ("not",)
    save("finite.json", dict(binary=replay(functions(range(16), 2), NAND),
                             ternary=replay(IMPLICATION, LATTICE), negative=record(failed)))
    save("graphs.json", arithmetic())
    timings = {}
    for seed, target in product(SEEDS, (NAND, NOR)):
        data, times = transfer(seed, target)
        name = f"{target.name}_{seed}"
        save(name+".json", data)
        timings[name] = times
        print(name, data["stage"], len(data["test"]),
              {k: v["groups"]["all"]["emitted"] for k, v in data["arms"].items()}, flush=True)
    save("resources.json", dict(seconds_by_search=timings, wall_seconds=perf_counter()-start,
                                python=platform.python_version(), platform=platform.platform(),
                                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results"))
