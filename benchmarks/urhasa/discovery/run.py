"""Frozen fit, independent native adjudication and per-expression traces."""
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random
import resource
from time import perf_counter

from san.hasa.urhasa import UrHASA, Inconsistent
from .worlds import SEEDS, FAMILIES, DEPTHS, world, oracle_maps, universe, images, kind, trees

ARMS = {"primitive": ("primitive", None), "guess": ("guess", None)}
for order in ("whole", "bottom"):
    for cap in (1, 4, None):
        ARMS[f"{order}_{cap or 'all'}"] = (order, cap)


def latent_map(w, left, right, corr):
    m = dict(zip(w.source_values, corr))
    return tuple(right.labels.index(m[x]) for x in left.labels)


def verify_witness(w, src, dst, table, why, n, arity, maps):
    vals = []
    for corr in why.maps:
        p = latent_map(w, src, dst, corr)
        assert p in maps
        args = tuple(p.index(dst.labels.index(x)) for x in why.arguments)
        i = sum(x*n**(arity-1-j) for j, x in enumerate(args))
        vals.append(dst.labels[p[table[i]]])
    assert tuple(vals) == why.outputs and vals[0] != vals[1]


def check_core(w, src, dst, family, n, arity, maps):
    expected = universe(family, n, arity)
    common = {t for t in expected if len(images(t, n, arity, maps)) == 1}
    got = {}
    for entry in w.core(arity):
        native, _ = src.table(entry.source, arity)
        other, _ = dst.table(entry.target, arity)
        assert native == other and native not in got
        got[native] = [entry.source, entry.target]
    assert set(got) == common
    return dict(all=len(expected), common=len(got),
                operations=[(k, *v) for k, v in sorted(got.items())])


def panel(family, seed, depths=DEPTHS):
    start = perf_counter()
    a, b = world(family, seed)
    n = len(a.labels)
    arity = 1 if family.startswith("cycle") else 3
    left = a.rows(Random(seed*31+1))
    right = b.rows(Random(seed*31+2))
    fit = UrHASA.discover(left, right)
    initial_work = fit.work()
    if arity == 3:
        assert all(arity not in side for side in initial_work)
    ids = tuple(a.labels.index(x) for x in fit.forward.questions())
    batch = sorted(ids)
    # Audit minimum query count by comparing all admissible images of each
    # source operation at every candidate subset size up to the returned size.
    primitives = [(k, a.table((name, *range(k)), k)[0]) for name, (k, _) in a.operators.items()]

    def enough(points):
        perms = oracle_maps(n, points)
        return all(len(images(table, n, k, perms)) == 1 for k, table in primitives)

    assert enough(ids) and all(not enough(s) for k in range(len(ids))
                               for s in combinations(range(n), k))

    def refine(points):
        return fit.observe([(a.labels[x], b.labels[x]) for x in points])

    levels = {"none": [], "one": [ids[0]], "batch": batch}
    fitted = {k: refine(v) for k, v in levels.items()}
    try:
        fit.observe([(a.labels[0], b.labels[0]), (a.labels[0], b.labels[1])])
    except Inconsistent:
        pass
    else:
        raise AssertionError("inconsistent observations should fail")
    # Deliberately give a complete but false convention that is internally legal.
    wrong = next(p for p in oracle_maps(n) if any(
        images(t, n, k, [p]) != {t} for k, t in primitives))
    bad = fit.observe([(a.labels[i], b.labels[j]) for i, j in enumerate(wrong)])
    times = {"setup_including_audit": perf_counter()-start}
    # Saturate local target vocabularies only after fitting. No test trees yet.
    start = perf_counter()
    for model in (fit._a, fit._b):
        for k in range(1, arity+1):
            model.catalogue(k)
    times["prepare"] = perf_counter()-start
    for key in ARMS:
        times[key] = 0.0
    results = []
    for side, (src, dst) in enumerate(((a,b), (b,a))):
        name = ("forward", "backward")[side]
        cases = list(trees(src, family, seed, side, depths))
        assert len({t for _, t in cases}) == len(cases)
        sealed = []
        for depth, t in cases:
            table, size = src.table(t, arity)
            t_bad = getattr(bad, name).write(t)
            false_table, _ = dst.table(t_bad, arity)
            sealed.append((depth, t, table, size, kind(table, n, arity),
                           sum(x != y for x, y in zip(table, false_table))))
        for level, fixed in levels.items():
            writer = getattr(fitted[level], name)
            maps = oracle_maps(n, fixed)
            assert {latent_map(writer, src, dst, p) for p in writer.correspondences} == set(maps)
            case_rows = []
            for depth, expr, table, size, group, bad_errors in sealed:
                safe = len(images(table, n, arity, maps)) == 1
                outcomes = {}
                for key, (order, cap) in ARMS.items():
                    start = perf_counter()
                    r = writer.translate(expr, order=order, checks=cap)
                    times[key] += perf_counter()-start
                    if r.witness is not None:
                        assert not safe and r.status == "ambiguous"
                        verify_witness(writer, src, dst, table, r.witness, n, arity, maps)
                    if key in ("whole_1", "whole_4", "whole_all", "bottom_all"):
                        assert (r.term is not None) == safe
                    errors, ops, null = None, None, None
                    if r.term is not None:
                        native, ops = dst.table(r.term, arity)
                        errors = sum(x != y for x, y in zip(table, native))
                        null = sum(x != (y+1) % n for x, y in zip(table, native))
                        if order != "guess":
                            assert safe and errors == 0 and null == len(table)
                    outcomes[key] = [r.status, errors, ops, r.checks, r.cells, null]
                case_rows.append([depth, expr, size, table, group, safe, bad_errors, outcomes])
            core = {k: check_core(writer, src, dst, family, n, k, maps) for k in range(1, arity+1)}
            results.append(dict(direction=name, level=level, anchors=fixed, maps=len(maps),
                                core=core, cases=case_rows))
    return dict(seed=seed, family=family, rows=[left,right], latent_labels=[a.labels,b.labels],
                batch=batch, wrong=wrong, fit_work=initial_work, final_work=fit.work(),
                panels=results), times


def main(out, *, odd=False):
    if not __debug__:
        raise RuntimeError("assertions required")
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    times = {}
    seeds, depths = ((84501, 84502, 84503), (5, 7, 9)) if odd else (SEEDS, DEPTHS)
    for seed in seeds:
        bundle = []
        for family in FAMILIES:
            data, measures = panel(family, seed, depths)
            bundle.append(data)
            times[f"{seed}_{family}"] = measures
            print(seed, family, data["batch"],
                  [(p["level"], sum(x[5] for x in p["cases"])) for p in data["panels"]], flush=True)
        raw = json.dumps(bundle, separators=(",", ":")).encode()
        (out/f"{seed}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    resources = dict(seconds=perf_counter()-start, times=times,
                     rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"resources.json").write_text(json.dumps(resources, indent=2)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--odd", action="store_true")
    args = parser.parse_args()
    main(args.directory or Path(__file__).with_name("odd" if args.odd else "results"), odd=args.odd)
