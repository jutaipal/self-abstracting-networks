"""Unit and regression tests for the corrected multiplicative parallel-slope detector."""
import itertools
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from extension_fast import clique_counts
from graph_autoseed import decode
import local_extension as le
import overnight_counts as oc
import slope_search as ss


def _in_memory_eval(H, keys, n, norm, alpha_skirt=0.05):
    """Helper: run stream_null_stats + evaluate_slopes on an in-memory count matrix H."""
    draws = len(H) - 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        obs = {k: int(H[0, i]) for i, k in enumerate(keys) if H[0, i] > 0}
        paths = []
        for start in range(0, draws, 32):
            size = min(32, draws - start)
            rows = [{k: int(H[start + 1 + r, i]) for i, k in enumerate(keys) if H[start + 1 + r, i] > 0}
                    for r in range(size)]
            p = tmp / f'{start}.npz'
            oc.save(p, rows)
            paths.append((start, p))
        stats = ss.stream_null_stats(obs, paths, draws)
        peaks, recs = ss.evaluate_slopes(obs, stats, n, norm, draws, alpha_skirt=alpha_skirt)
        return obs, stats, peaks, recs


class SlopeSearchTests(unittest.TestCase):
    def setUp(self):
        self.norm4 = le.normalizer(4, tuple(itertools.permutations(range(4))))

    def test_flip_sig_handles_exchange(self):
        # Node 1 has only 1 edge to parent (0->u: x=1); node 2 has 0->v and u->v (y=1|16=17).
        # Toggling bit 0 of x disconnects u from parent (q[0]=0), but u connects to v via u->v
        # and v connects to parent via 0->v, so exchange must yield a valid connected key!
        k = self.norm4((1, 17))
        q = ss.flip_sig((1, 17), [(0, 0)], 4, self.norm4)
        self.assertIsNotNone(q)
        self.assertEqual(len(q), 2)
        self.assertNotEqual(q, k)

    def test_orbit_stabilizer_unique_flanks(self):
        # Verify flanks_by_b maps each unique canonical d once and collects all split c targets
        k = self.norm4((3, 17))
        sq2, flanks = ss.squares_for(k, 4, self.norm4)
        self.assertTrue(len(sq2) > 0)
        for b, d_map in flanks.items():
            for d, c_set in d_map.items():
                self.assertNotEqual(d, k)
                self.assertNotEqual(d, b)
                self.assertTrue(len(c_set) >= 1)
                self.assertNotIn(k, c_set)
                self.assertNotIn(b, c_set)
                self.assertNotIn(d, c_set)

    def test_streaming_stats_match_numpy(self):
        rng = np.random.default_rng(17)
        draws = 75
        keys = [(1,), (3,), (1, 1), (1, 3), (1, 7)]
        H = rng.poisson([0.5, 2.0, 10.0, 50.0, 0.1], size=(draws + 1, len(keys))).astype(np.int64)
        H[0, 2] += 500
        _, stats, _, _ = _in_memory_eval(H, keys, 4, self.norm4)
        Z = H * (draws + 1) - H.sum(axis=0)
        for i, k in enumerate(keys):
            idx = ss._lookup_stats(stats, k)
            self.assertGreaterEqual(idx, 0)
            self.assertEqual(int(stats['totals'][idx]), int(H[:, i].sum()))
            expected_sigma = math.sqrt(float(np.mean(Z[:, i].astype(np.float64) ** 2)))
            self.assertAlmostEqual(float(stats['sigma'][idx]), expected_sigma, places=7)
            col = H[:, i].astype(np.float64)
            trimmed = np.delete(col, int(np.argmax(col)))
            mu_t = float(trimmed.mean())
            expected_phi = max(1.0, float(trimmed.var(ddof=1)) / mu_t) if mu_t > 0 else 1.0
            self.assertAlmostEqual(float(stats['phi_trim'][idx]), expected_phi, places=7)

    def test_delta_peak_no_false_positive_regression(self):
        # Regression for commit 1ebd0da bug: giant peak at d must NOT trigger false shoulders
        # at 2-edit neighbours with pure noise!
        base_x, base_y = 1, 1 | (1 << 4)
        bits = [(0, 1), (0, 6), (1, 1), (1, 7)]
        blocks = []
        for mask in range(16):
            x, y = base_x, base_y
            for bi, (p, b) in enumerate(bits):
                if (mask >> bi) & 1:
                    if p == 0: x ^= (1 << b)
                    else: y ^= (1 << b)
            ck = self.norm4((x, y))
            g = decode(ck)
            a = np.array([[(r >> i) & 1 for i in range(6)] for r in g], bool)
            blocks.append((mask, ck, clique_counts(a, [(0, 1, 2, 3)], 2)))
        ckeys = [b[1] for b in blocks]
        all_keys = sorted(set().union(*(b[2] for b in blocks)))
        mat = np.array([[b[2].get(k, 0) for k in all_keys] for b in blocks], np.int64)

        rng = np.random.default_rng(101)
        draws = 199
        m = rng.poisson(3, size=(draws + 1, 16))
        m[0, 0] += 300000
        H = m @ mat
        _, _, peaks, recs = _in_memory_eval(H, all_keys, 4, self.norm4)
        self.assertIn(ckeys[0], peaks)
        false_sh = [r['path'] for r in recs if len(r['path']) == 2 and r['p'] <= 0.05]
        self.assertEqual(false_sh, [])

    def test_fuzzy_peak_cancelled_and_rare_motif_recovered(self):
        base_x, base_y = 1, 1 | (1 << 4)
        bits = [(0, 1), (0, 6), (1, 1), (1, 7)]
        blocks = []
        for mask in range(16):
            x, y = base_x, base_y
            for bi, (p, b) in enumerate(bits):
                if (mask >> bi) & 1:
                    if p == 0: x ^= (1 << b)
                    else: y ^= (1 << b)
            ck = self.norm4((x, y))
            g = decode(ck)
            a = np.array([[(r >> i) & 1 for i in range(6)] for r in g], bool)
            blocks.append((mask, ck, clique_counts(a, [(0, 1, 2, 3)], 2)))
        ckeys = [b[1] for b in blocks]
        all_keys = sorted(set().union(*(b[2] for b in blocks)))
        mat = np.array([[b[2].get(k, 0) for k in all_keys] for b in blocks], np.int64)

        rng = np.random.default_rng(202)
        draws = 199
        # 1) Pure 5% fuzzy peak: zero false shoulders!
        m = rng.poisson(3, size=(draws + 1, 16))
        for mask in range(16):
            w = bin(mask).count('1')
            m[0, mask] += rng.binomial(300000, (0.05 ** w) * (0.95 ** (4 - w)))
        H = m @ mat
        _, _, _, recs = _in_memory_eval(H, all_keys, 4, self.norm4)
        false_sh = [r['path'] for r in recs if len(r['path']) == 2 and r['p'] <= 0.05]
        self.assertEqual(false_sh, [])

        # 2) 1% fuzzy peak + genuine rare motif (+60) at 2-edit corner ckeys[3]:
        # ckeys[3] is strictly below both 1-edit flanks (~3000), yet MUST be recovered!
        m2 = rng.poisson(3, size=(draws + 1, 16))
        for mask in range(16):
            w = bin(mask).count('1')
            m2[0, mask] += rng.binomial(300000, (0.01 ** w) * (0.99 ** (4 - w)))
        m2[0, 3] += 60
        H2 = m2 @ mat
        _, _, _, recs2 = _in_memory_eval(H2, all_keys, 4, self.norm4)
        called = {r['path'] for r in recs2 if len(r['path']) == 2 and r['p'] <= 0.05}
        self.assertIn(ckeys[3], called)
        self.assertEqual(called - {ckeys[3]}, set())

    def test_no_128_candidate_limit_suppression(self):
        # Create 200 distinct 2-node signatures where the 199th by pooled total
        # is a genuine rare shoulder behind two stronger rivals: must still be detected!
        # Use 200 synthetic 1-node/2-node keys by simply checking rank > 128 on real
        # disjoint components + 150 high-count dummy keys.
        rng = np.random.default_rng(303)
        draws = 99
        # Base keys: (1,1) dominant, (1,3) rival, (1,7) rare target (rank > 150!)
        c_dummies = set()
        for x in range(1, 32):
            for y in range(16, 1024):
                ck = self.norm4((x, y))
                if ck not in ((1, 1), (1, 3), (1, 7)):
                    c_dummies.add(ck)
                if len(c_dummies) >= 150:
                    break
            if len(c_dummies) >= 150:
                break
        c_dummies = sorted(c_dummies)
        self.assertGreaterEqual(len(c_dummies), 150)
        keys = [(1, 1), (1, 3), (1, 7)] + c_dummies
        H = np.zeros((draws + 1, len(keys)), dtype=np.int64)
        # Fill dummy keys with high background count 200 (so all dummies rank above (1,7)!)
        H[:, 3:] = rng.poisson(200, size=(draws + 1, len(c_dummies)))
        H[:, :3] = rng.poisson(3, size=(draws + 1, 3))
        H[0, 0] += 300000  # (1,1)
        H[0, 1] += 90      # (1,3)
        H[0, 2] += 30      # (1,7)
        _, _, _, recs = _in_memory_eval(H, keys, 4, self.norm4)
        rec_17 = next((r for r in recs if r['path'] == (1, 7)), None)
        self.assertIsNotNone(rec_17)
        self.assertGreater(rec_17['rank_pooled'], 128)
        self.assertLessEqual(rec_17['p'], 0.05)

    def test_screen_reuses_cache_and_writes_audit(self):
        # End-to-end test of slope_search.screen() on a small synthetic graph with a 4-clique
        rng = np.random.default_rng(404)
        n_nodes = 20
        a = np.zeros((n_nodes, n_nodes), dtype=bool)
        for i in range(4):
            for j in range(4):
                if i != j:
                    a[i, j] = True
        # Plant a strong sink motif on nodes 4..15
        for v in range(4, 16):
            a[0, v] = True
            a[1, v] = True
        for i in range(4, n_nodes):
            for j in range(4, n_nodes):
                if i != j and rng.random() < 0.15:
                    a[i, j] = True

        class Args:
            draws = 19
            swaps = 5
            alpha = 0.05
            max_tests = 1
            workers = 1
            depth = 6
            checkpoint = ''

        with tempfile.TemporaryDirectory() as tmp:
            Args.checkpoint = tmp
            cliques = sorted(le.clique_seeds(a))
            emb = [q for p in cliques for q in itertools.permutations(p)]
            mask = np.zeros_like(a)
            for p in cliques:
                mask[np.ix_(p, p)] = True
            import extension_fast as ref
            rng1 = np.random.default_rng(55)
            hub, _ = ref.shuffle(a, mask, rng1, 5 * int(a.sum()))
            obs = ref.clique_counts(a, cliques, 2)
            orders = tuple(itertools.permutations(range(4)))
            job = (hub, mask, 5 * int(a.sum()), ref.shuffle, emb, 4, self.norm4, 2, ref.extend, cliques, orders)
            r1 = ss.screen(job, np.random.default_rng(77), Args, None, 4, self.norm4, observed_counts=obs)
            # Re-run from cache with identical RNG: must produce identical results
            r2 = ss.screen(job, np.random.default_rng(77), Args, None, 4, self.norm4, observed_counts=obs)
            self.assertEqual([x[0] for x in r1], [x[0] for x in r2])
            cache_dir = Path(tmp) / r1[0][0]['cache']
            self.assertTrue((cache_dir / 'scores.tsv').exists())
            self.assertTrue((cache_dir / 'slope_scores.tsv').exists())


if __name__ == '__main__':
    unittest.main()
