"""Small finite correctness audit. All dynamics and projections are explicit."""
import csv
import json
from collections import Counter
from dataclasses import asdict
from itertools import permutations, product
from pathlib import Path
from random import Random
import sys

from san.hasa import BackwardForwardSolver, derive_clock
from san.hasa.urhasa import Language, Op, UrHASA
from san.visionary import SemanticComposer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
from test_backward_forward import brute, triplets

SEEDS = list(range(270101, 270109))
SETTINGS = ("clean", "one_error", "sensor_permutation", "blind", "shifted_sensor")
N, LENGTH = 31, 7


def signals():
    """A discrete, update-by-one clock and a time-reversal-invariant sensor."""
    a = Language.finite('a', range(7), [Op('advance', 1, lambda i: (i+1) % 7)])
    b = Language.finite('b', range(7), [Op('stride', 1, lambda i: (i+2) % 7)])
    bridge = UrHASA.fit(a, b, max_ops=4, budget=500).require_total()
    translated = bridge.forward.write(('advance', 0))
    assert all(a.evaluate(('advance', 0), i) == b.evaluate(translated, i) for i in range(7))
    rows = {}
    for tag, visible, ys, starts, horizon in [
            ("anchored", True, [3,4,5], [0], 6),
            ("origin_free", True, [3,4,5], None, 6),
            ("repeat", True, [3,4,5], [0], 10),
            ("reflection_hidden", False, [0,1,2,3], None, 0),
            ("reflection_anchored", False, [0,1,2,3], [0], 0),
            ("impossible", True, [1,3,5], None, 6)]:
        def read(i):
            return i if visible else min(i, 7-i)
        solver = BackwardForwardSolver.from_urhasa(b, translated, read)
        r = solver.orient(ys, max_elapsed=horizon, starts=starts)
        rows[tag] = dict(order=r.status, times=sorted(r.recorded.times),
                         histories=[asdict(x) for x in r.recorded.feasible],
                         reversed_histories=[asdict(x) for x in r.reversed.feasible])
    assert rows['anchored']['times'] == [3] and rows['origin_free']['times'] == list(range(7))
    assert rows['repeat']['times'] == [3,10]
    assert rows['reflection_hidden']['order'] == 'ambiguous'
    assert rows['reflection_anchored']['order'] == 'recorded'
    assert rows['impossible']['order'] == 'neither'
    return dict(translated=translated, queries=rows)


def composer():
    # The update is supplied, not a property learned from the names or claimed of SC.
    sc = SemanticComposer()
    names = ('autoseed','biophysics','hierarchical_self_abstractor','splintered_hyperspheres')
    states = [(a,b,m) for a,b in permutations(names,2) for m in ('nested_inject','contrast_peel')]

    def step(s):
        a,b,m = s
        others = [u for u in names if u != b]
        c = others[(others.index(a)+1) % 3] if m == 'nested_inject' else a
        return b,c,m

    solver = BackwardForwardSolver.from_composer(sc, states, step)
    readings = {}
    for a,b,m in states:
        bp = sc.compose(base=sc.library[a], inject=[sc.library[b]], mode=m, target_medium='science')
        readings[a,b,m] = tuple(bp.target_vector_7d)
    raw = []
    for s in states:
        series = [readings[s],readings[step(s)],readings[step(step(s))]]
        for width in (1,2,3):
            tr = series[:width]
            result = solver.solve(tr, max_elapsed=0)
            expected = brute(step, readings.__getitem__, states, 0, tr, 0)
            assert triplets(result) == expected and (s,0,0) in expected
            raw.append(dict(program=s, width=width, feasible=[h.start for h in result.feasible]))
    return dict(distinct_readings=len(set(readings.values())), programs=len(states), raw=raw,
        multiplicities={str(w):dict(Counter(str(len(r['feasible'])) for r in raw if r['width']==w))
                        for w in (1,2,3)})


def graphs():
    possible = list(product(range(3), repeat=2))
    counts = Counter()
    for mask in range(512):
        edges = [e for i,e in enumerate(possible) if mask & (1 << i)]
        for start in range(1,8):
            origins = [i for i in range(3) if start & (1 << i)]
            counts[derive_clock(origins,edges).status] += 1
    return dict(counts)


def pilot():
    # Each independent seed defines a whole system. All phase queries on that
    # system are dependent. Permute the sensor once per system, not per query.
    rows = []
    certificates = {}
    for seed in SEEDS:
        rng = Random(seed)
        states = list(range(N))
        rng.shuffle(states)
        f = dict(zip(states, states[1:]+states[:1])).__getitem__
        symbols = [rng.randrange(5) for _ in range(N)]
        perm = symbols.copy()
        rng.shuffle(perm)
        for label in SETTINGS:
            supplied = perm if label == 'sensor_permutation' else symbols
            # Adversarial follow-up. A phase error in the observation model
            # preserves all trajectory structure while changing its time labels.
            if label == 'shifted_sensor':
                supplied = [symbols[f(s)] for s in range(N)]
            if label == 'blind':
                supplied = [0]*N
            obs = supplied.__getitem__
            solver = BackwardForwardSolver(range(N), f, obs)
            if label == 'clean':
                cert = solver.time_separation(LENGTH, max_elapsed=N-1, starts=states[:1])
                bound = (cert.distance+1)//2
                counter = solver.solve(cert.overlap_witness, starts=states[:1],
                                       max_elapsed=N-1, error=bound)
                assert set(cert.pair) <= {(h.start,h.elapsed) for h in counter.feasible}
                certificates[seed] = dict(**asdict(cert), first_ambiguity=bound,
                                           tolerates_one=cert.tolerates(1))
            for t in range(N):
                y = [symbols[states[(t+i)%N]] for i in range(LENGTH)]
                if label == 'blind':
                    y = [0]*LENGTH
                e = int(label == 'one_error')
                if e:
                    y[3] = (y[3]+1)%5
                args = dict(max_elapsed=N-1, starts=states[:1], error=e)
                direction = solver.orient(y, **args)
                r = direction.recorded
                for tr, answer in ((y,r), (y[::-1],direction.reversed)):
                    expected = brute(f, obs, states[:1], N-1, tr, e)
                    assert triplets(answer) == expected
                if label == 'shifted_sensor':
                    assert (t-1) % N in r.times
                elif label != 'sensor_permutation':
                    assert t in r.times
                rows.append(dict(seed=seed,scenario=label,true_time=t,trace=''.join(map(str,y)),
                    possible=','.join(map(str,sorted(r.times))),count=len(r.feasible),
                    truth=int(t in r.times),identified=int(r.identified_time is not None),
                    wrong_unique=int(r.identified_time is not None and r.identified_time!=t),
                    orientation=direction.status,**asdict(r.work)))
    summaries = {}
    for label in SETTINGS:
        group = [r for r in rows if r['scenario']==label]
        summaries[label] = dict(queries=len(group),
            contains_truth=sum(r['truth'] for r in group),
            identified=sum(r['identified'] for r in group),
            wrong_unique=sum(r['wrong_unique'] for r in group),
            infeasible=sum(r['count']==0 for r in group),
            ambiguous=sum(r['count']>1 for r in group),
            directions=dict(Counter(r['orientation'] for r in group)),
            per_seed_identified=[sum(r['identified'] for r in group if r['seed']==s) for s in SEEDS],
            work_totals={k:sum(r[k] for r in group)
                         for k in ('observation_tests','predecessor_edges','replay_steps','replay_observations')})
    return rows,summaries,certificates


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    sc = composer()
    rows,summary,certificates = pilot()
    with (dest/'queries.tsv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (dest/'programs.json').write_text(json.dumps(sc.pop('raw'),indent=2)+'\n')
    result = dict(seeds=SEEDS,certificates=certificates,states=N,length=LENGTH,cycles=summary,
                  graph_classes=graphs(),sc=sc,urhasa=signals())
    (dest/'results.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('OK',len(rows),'cycle queries, both orders,',sum(result['graph_classes'].values()),
          'graphs with origins and',sc['programs']*3,'SC observations')


if __name__=='__main__':
    main()
