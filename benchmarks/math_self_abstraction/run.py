"""Run with thread counts pinned. All costs include exact rollback information."""
import argparse
import json
import platform
import resource
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from algebra import construct, evaluate
from abstract import ZERO, learn, header, score, optimal, encode, decode, bits
from recognise import fit, infer, inputs, shortlist, matching
from tasks import dataset, check, EXTRA

SEEDS = (72101, 72103, 72109, 72113, 72119, 72133)


def clock(fn):
    start = perf_counter_ns()
    result = fn()
    return result, (perf_counter_ns()-start)*1e-6


def benchmark(fn, repeats=7, loops=16):
    fn()
    return [round(clock(lambda: [fn() for _ in range(loops)])[1]/loops, 6)
            for _ in range(repeats)]


def measure(x, lib, mode, ids, truth, unseen):
    stream = encode(x, lib, mode, ids)
    decoded = decode(stream, len(x))
    verified = check(decoded, truth)
    cost = bits(x, lib, mode, ids)
    setup = header(lib[1:], mode)
    assert setup + int(cost.sum()) == len(stream)
    return dict(total=len(stream), setup=setup, verified=verified,
                reuse=int(np.count_nonzero(ids)), calls=ids.tolist(),
                known=int(cost[~unseen].sum()), novel=int(cost[unseen].sum()))


def recover(bank, lib):
    return [[int(tuple(v) in set(map(tuple, lib[1:, s]))) for v in bank[s, :8]]
            for s in (0, 1)]


def trial(seed, null=False):
    bank, batches = dataset(seed, null)
    x = [construct(u[0]) for u in batches]
    for forms, (_, a, _, _) in zip(x, batches):
        assert np.array_equal(forms[:, 0], a)
    records = dict(seed=seed, null=null, bank=bank.tolist(), learn={}, arms={})
    times = dict(seed=seed, null=null, mining_ms={}, train_ms={}, search_ms={}, end_to_end_ms={})
    y, truth, origins, native = batches[3]
    unseen = origins[:, 1] >= 8
    records.update(n=len(y), n_novel=int(unseen.sum()), test_origins=origins.tolist(),
                   test_native=native.tolist())
    libs = []
    for mode, name in enumerate(("power", "falling", "both")):
        (lib, trace), elapsed = clock(lambda: learn(x[0], mode))
        libs.append(lib)
        times["mining_ms"][name] = elapsed
        records["learn"][name] = dict(trace=trace, retained=len(lib)-1,
                                       recovered=None if null else recover(bank, lib))
        for label, d in [("flat_"+name, ZERO), ("mine_"+name, lib)]:
            ids = optimal(x[3], d, mode)
            records["arms"][label] = measure(x[3], d, mode, ids, truth, unseen)
    lib = libs[2]
    # Retain all learned bodies in a single language, even if expensive.
    for mode, name in enumerate(("power", "falling")):
        ids = optimal(x[3], lib, mode)
        records["arms"]["translate_"+name] = measure(x[3], lib, mode, ids, truth, unseen)
        # Freeze the single-language dictionary and add only a second residual code.
        records["arms"]["recode_"+name] = measure(x[3], libs[mode], 2,
            optimal(x[3], libs[mode], 2), truth, unseen)
    if null:
        return records, times

    # Falsification arm. Give both learners only members of one source population.
    records["one_source"] = {}
    for side, label in enumerate(("power", "falling")):
        train = batches[0][2][:, 0] == side
        test = origins[:, 0] == side
        subset = x[3][test]
        row = dict(n=int(test.sum()))
        for code, key in ((side, "native"), (2, "mixed")):
            vocab, _ = learn(x[0][train], code)
            ids = optimal(subset, vocab, code)
            row[key] = measure(subset, vocab, code, ids, truth[test], unseen[test])
        records["one_source"][label] = row

    labels, times["teacher_ms"] = clock(lambda: optimal(x[1], lib, 2))
    q = len(lib)
    freq = np.bincount(labels, minlength=q)
    functions = dict(full=lambda y, a: None,
                     frequency=lambda y, a: shortlist(np.broadcast_to(freq, (len(y), q))),
                     matches=lambda y, a: shortlist(matching(a, lib)))
    records["nn_bytes"] = {}
    for name, view in [("values", "values"), ("power_nn", 0), ("falling_nn", 1),
                       ("both_nn", "both"), ("permuted", "both")]:
        lab = np.random.default_rng(seed+388).permutation(labels) if name=="permuted" else labels
        params, elapsed = clock(lambda: fit(inputs(batches[1][0], x[1], view), lab, q, seed+1))
        records["nn_bytes"][name] = sum(t.nbytes for t in params)
        times["train_ms"][name] = elapsed
        functions[name] = lambda y, a, par=params, v=view: shortlist(infer(par, inputs(y, a, v)))

    def choose(fun, data, forms):
        ids = fun(data, forms)
        if ids is None:
            return optimal(forms, lib, 2)
        k = score(forms, lib, 2, ids).argmin(axis=1)
        return ids[np.arange(len(ids)), k]

    records["checks_per_form"] = dict(full=q, shortlist=min(3, q))
    records["confirm"] = {}
    for name, fun in functions.items():
        for stage in (2, 3):
            data, a, orig, _ = batches[stage]
            picked = choose(fun, data, x[stage])
            out = measure(x[stage], lib, 2, picked, a, orig[:, 1] >= 8)
            regret = bits(x[stage], lib, 2, picked) - score(x[stage], lib, 2).min(axis=1) - (q-1).bit_length()
            assert (regret >= 0).all()
            out.update(minimum=int((regret==0).sum()), worst=int(regret.max()),
                       lost_bits=int(regret.sum()))
            if stage==2:
                records["confirm"][name] = out
            else:
                records["arms"][name] = out
        times["search_ms"][name] = benchmark(lambda: choose(fun, y, x[3]))
        def pipeline():
            z = construct(y)
            selected = choose(fun, y, z)
            return encode(z, lib, 2, selected)
        times["end_to_end_ms"][name] = benchmark(pipeline, loops=2)

    # Reconstructed predictors execute the identical canonical graph after decoding.
    raw = x[3][:, 0].copy()
    stream = encode(x[3], lib, 2, optimal(x[3], lib, 2))
    rebuilt = decode(stream, len(y))
    assert np.array_equal(raw, rebuilt)
    times["decode_ms"] = benchmark(lambda: decode(stream, len(y)), loops=2)
    times["predict_raw_ms"] = benchmark(lambda: evaluate(raw, EXTRA), loops=64)
    times["predict_rebuilt_ms"] = benchmark(lambda: evaluate(rebuilt, EXTRA), loops=64)
    return records, times


def run(seeds, dest):
    dest.mkdir(parents=True, exist_ok=True)
    timings = []
    for seed in seeds:
        for null in (False, True):
            record, times = trial(seed, null)
            timings.append(times)
            filename = str(seed)+("_null" if null else "")+".json"
            (dest/filename).write_text(json.dumps(record, separators=(",", ":"))+"\n")
            print(filename, {k: round(v["total"]/record["n"], 3)
                             for k, v in record["arms"].items()}, flush=True)
    timing = dict(python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  timings=timings)
    (dest/"timing.json").write_text(json.dumps(timing, indent=1)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run([72001] if args.pilot else SEEDS, args.out)
