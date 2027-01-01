"""Independent forward enumeration is the oracle for backward inference."""
import itertools as it
import unittest

from san.hasa import BackwardForwardSolver, derive_clock
from san.hasa.urhasa import Language, Op
from san.visionary import SemanticComposer


def brute(step, observe, starts, horizon, trace, error, loss=lambda y, z: int(y != z)):
    results = set()
    for seed in starts:
        x = seed
        predicted = []
        for _ in range(horizon + len(trace)):
            predicted.append(observe(x))
            x = step(x)
        for t in range(horizon + 1):
            d = sum(loss(y, z) for y, z in zip(trace, predicted[t:]))
            if d <= error:
                results.add((seed, t, d))
    return results


def triplets(result):
    return {(h.start, h.elapsed, h.loss) for h in result.feasible}


class ReplayTests(unittest.TestCase):
    def test_exhaustive_three_states(self):
        states = range(3)
        for update in it.product(states, repeat=3):
            for sensor in it.product(range(2), repeat=3):
                step, obs = update.__getitem__, sensor.__getitem__
                solver = BackwardForwardSolver(states, step, obs)
                for ys in it.product(range(2), repeat=3):
                    for e in (0, 1):
                        for starts in ((0,), (0, 1, 2)):
                            expected = brute(step, obs, starts, 3, ys, e)
                            actual = solver.solve(ys, starts=starts, max_elapsed=3, error=e)
                            self.assertEqual(triplets(actual), expected)
                            self.assertEqual(len(actual.feasible), len(expected))
                            self.assertEqual(actual.times, {t for _, t, _ in expected})

    def test_clock_and_direction_separate(self):
        c = BackwardForwardSolver(range(7), lambda x: (x+1) % 7, lambda x: x)
        y = (3, 4, 5)
        self.assertEqual(c.solve(y, max_elapsed=6, starts=[0]).identified_time, 3)
        self.assertEqual(c.solve(y, max_elapsed=10, starts=[0]).times, {3, 10})
        self.assertEqual(c.solve(y, max_elapsed=6).times, set(range(7)))
        self.assertEqual(c.orient(y, max_elapsed=6).status, 'recorded')
        self.assertEqual(c.orient(reversed(y), max_elapsed=6).status, 'reversed')
        self.assertEqual(c.orient([3, 5], max_elapsed=6).status, 'neither')
        self.assertEqual(c.orient([3, 5], max_elapsed=6, error=1).status, 'ambiguous')
        flip = BackwardForwardSolver([0, 1], lambda x: 1-x, lambda x: x)
        view = flip.orient([1, 0], starts=iter([0]), max_elapsed=1)
        self.assertEqual(view.recorded.identified_time, 1)
        self.assertEqual(view.status, 'ambiguous')

    def test_hidden_reversal(self):
        c = BackwardForwardSolver(range(7), lambda x: (x+1) % 7, lambda x: min(x, 7-x))
        self.assertEqual(c.orient([0, 1, 2, 3], max_elapsed=0).status, 'ambiguous')
        self.assertEqual(c.orient([0, 1, 2, 3], starts=[0], max_elapsed=0).status, 'recorded')

    def test_no_unique_seed_even_with_unique_time(self):
        c = BackwardForwardSolver(range(4), lambda x: min(x+1, 3), lambda x: int(x >= 2))
        r = c.solve([0, 1], starts=[0, 1], max_elapsed=1)
        self.assertEqual(triplets(r), {(0, 1, 0), (1, 0, 0)})
        r = c.solve([0], starts=[0, 1], max_elapsed=0)
        self.assertEqual((r.identified_time, r.status), (0, "ambiguous"))

    def test_mdl_is_not_evidence_of_unique_time(self):
        c = BackwardForwardSolver(range(3), lambda x: (x+1) % 3, lambda x: x)
        r = c.solve([2, 0], max_elapsed=2, time_bits=lambda t: (1, 2, 2)[t])
        self.assertEqual([(h.elapsed, h.bits) for h in r.shortest], [(0, 3)])
        self.assertIsNone(r.identified_time)
        q = c.solve([2, 0], max_elapsed=2, seed_bits=lambda x: (1, 2, 2)[x])
        self.assertEqual(q.shortest[0].elapsed, 2)
        self.assertEqual(triplets(r), triplets(q))
        self.assertEqual(len(c.solve([2, 0], max_elapsed=2).shortest), 3)

    def test_weighted_error(self):
        c = BackwardForwardSolver(range(4), lambda x: x//2, lambda x: x)
        loss = lambda y, x: max(y-x, 0) + 2*max(x-y, 0)
        r = c.solve([2, 1, 1], max_elapsed=5, loss=loss, error=2)
        self.assertEqual(triplets(r), brute(lambda x: x//2, lambda x: x, range(4),
                                           5, [2, 1, 1], 2, loss))
        self.assertEqual(r.work.replay_observations, 3*len(r.feasible))

    def test_replay_catches_changed_generator(self):
        table = [1, 0]
        c = BackwardForwardSolver(range(2), table.__getitem__, lambda x: x)
        table[0] = 0
        with self.assertRaisesRegex(ValueError, "generator changed"):
            c.solve([0, 1], max_elapsed=0)

    def test_invalid_domains_and_costs(self):
        for states in ([], [0, 0], [0]):
            with self.assertRaises(ValueError):
                BackwardForwardSolver(states, lambda x: 1, lambda x: x)
        c = BackwardForwardSolver(range(2), lambda x: x, lambda x: x)
        for kwargs in (dict(starts=[]), dict(starts=[2]), dict(error=-1), dict(error=0.5),
                       dict(loss=lambda y, x: -1), dict(seed_bits=lambda s: 0),
                       dict(time_bits=lambda t: 1), dict(time_bits=lambda t: -1)):
            with self.assertRaises(ValueError):
                c.solve([0], max_elapsed=2, **kwargs)
        with self.assertRaises(ValueError):
            c.solve([], max_elapsed=1)

    def test_robust_time_boundary(self):
        # All observations at this width. Cross-check the universal criterion,
        # not just pair distances and a few selected corruptions.
        for z in it.product((0,1), repeat=4):
            c = BackwardForwardSolver(range(4), lambda i: (i+1)%4, z.__getitem__)
            for starts in ([0], [0, 2]):
                d = c.time_separation(3, max_elapsed=3, starts=starts)
                for error in range(3):
                    def solve(ys):
                        return c.solve(ys, max_elapsed=3, starts=starts, error=error)
                    unique = all(len(solve(ys).times) <= 1 for ys in it.product(range(2), repeat=3))
                    self.assertEqual(d.tolerates(error), unique)
                    if not unique:
                        possible = {(h.start,h.elapsed) for h in solve(d.overlap_witness).feasible}
                        self.assertTrue(set(d.pair) <= possible)
        self.assertTrue(c.time_separation(3, max_elapsed=0).tolerates(100))

    def test_clocks_exhaustive(self):
        # Independent path sets through depth |V|. A path of that length
        # in a finite graph repeats a vertex and witnesses a reachable cycle.
        possible = list(it.product(range(3), repeat=2))
        for graph in range(1 << len(possible)):
            edges = [uv for i, uv in enumerate(possible) if (graph >> i) & 1]
            for mask in range(1, 8):
                origins = {x for x in range(3) if (mask >> x) & 1}
                r = derive_clock(origins, edges)
                layers = [origins]
                for _ in range(3):
                    layers.append({y for x, y in edges if x in layers[-1]})
                lengths = {v: [n for n, layer in enumerate(layers) if v in layer]
                           for v in set.union(*layers)}
                self.assertEqual(r.earliest, {x: min(ts) for x, ts in lengths.items()})
                if layers[-1]:
                    self.assertIsNone(r.rank)
                    self.assertIsNone(r.ticks)
                else:
                    self.assertEqual(r.rank, {x: max(ts) for x, ts in lengths.items()})
                    self.assertEqual(r.ticks is not None, all(len(ts) == 1 for ts in lengths.values()))

    def test_order_without_duration(self):
        x = derive_clock(['a'], [('a','c'), ('a','b'), ('b','c'), ('b','c'), ('z','z')])
        self.assertEqual(x.rank, {'a':0, 'b':1, 'c':2})
        self.assertEqual(x.earliest['c'], 1)
        self.assertEqual(x.status, 'order_only')
        self.assertIsNone(x.ticks)
        with self.assertRaises(ValueError):
            derive_clock([], [])

    def test_urhasa_term(self):
        lang = Language.finite('cycle', range(7), [Op('step', 1, lambda x: (x+1) % 7)])
        c = BackwardForwardSolver.from_urhasa(lang, ('step', ('step', 0)))
        self.assertEqual(c.solve([6, 1], starts=[0], max_elapsed=6).identified_time, 3)

    def test_sc_injection_hidden_by_projection(self):
        sc = SemanticComposer()
        programs = [('autoseed', 'biophysics', m) for m in ('nested_inject', 'contrast_peel')]
        bp = sc.compose(base=sc.library['autoseed'], inject=[sc.library['biophysics']],
                        mode='nested_inject', target_medium='science')
        obs = tuple(bp.target_vector_7d)
        c = BackwardForwardSolver.from_composer(sc, programs, lambda s: s)
        self.assertEqual(c.solve([obs], max_elapsed=0).status, 'ambiguous')
        rich = BackwardForwardSolver.from_composer(sc, programs, lambda s: s,
                                                    lambda b: (tuple(b.target_vector_7d), b.mode))
        self.assertEqual(rich.solve([(obs, bp.mode)], max_elapsed=0).status, 'unique')


if __name__ == '__main__':
    unittest.main()
