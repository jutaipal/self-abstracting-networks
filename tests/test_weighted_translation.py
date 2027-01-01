import itertools
import struct
import unittest

import numpy as np

from san.hasa import HASAOrchestrator, MissionSpec
from san.hasa.neural_archive import DenseReLU
from san.hasa.edge_program import Circuit, read_program
from san.hasa.weighted_translation import WeightedTranslationWorker, translate


def toy():
    rng = np.random.default_rng(671)
    return DenseReLU(tuple(rng.normal(size=d).astype("f") for d in [(8, 12), (12, 2)]),
                     (np.zeros(12, "f"), np.ones(2, "f")), 8)


class TranslationTests(unittest.TestCase):
    def test_standalone_graph_without_writer(self):
        # A graph fixture with nodes x, x - y, 1, implementing 2(x-y)+1.
        head = struct.pack("<4sIHBH", b"EGP1", 1, 2, 1, 1)
        body = struct.pack("<BhHB", 131, 0, 2, 3) + bytes([0,1, 1,254, 0,3, 3,2])
        r = translate(head+body, graph_weight=16)
        self.assertEqual(r.graph_bits, 0)
        np.testing.assert_array_equal(read_program(r.blob).dense().weights[0], [[2],[-2]])
        x = np.array([[3., 4.], [5., 1.]])
        np.testing.assert_array_equal(read_program(head+body).logits(x), [[-1], [9]])
        for b in (body[:-1], body+b"x", body[:-1]+b"\x04", body[:6]+b"\x01"+body[7:]):
            with self.assertRaises(ValueError):
                read_program(head+b)

    def test_extreme_floats_and_zero_planes(self):
        a = np.array([[2.**-149, 0, np.finfo("f").max], [-2.**-126, -0.5, 2**21]], "f")
        for w in (a, np.zeros_like(a)):
            source = DenseReLU((w,), (np.zeros(3, "f"),))
            g = translate(source, graph_weight=0)
            m = translate(g.blob, math_weight=0)
            self.assertEqual((g.math_bits, m.graph_bits), (0, 0))
            for block in (g,m):
                p = read_program(block.blob)
                self.assertEqual(p.dense().weights[0].tobytes(), w.tobytes())
                np.testing.assert_array_equal(p.logits(np.eye(2)), w)

    def test_pressure_and_cold_replay(self):
        source = toy()
        prev = translate(source, math_weight=0)
        x = np.random.default_rng(733).normal(size=(33, 8))
        for w in (1, 2, 3, 4, 8, 16, 64):
            r = translate(prev.blob, math_weight=w)
            self.assertEqual(r, translate(source, math_weight=w))
            self.assertEqual(r.blob, translate(r.blob, graph_weight=2, math_weight=2*w).blob)
            self.assertLessEqual(r.math_bits, prev.math_bits)
            self.assertGreaterEqual(r.graph_bits, prev.graph_bits)
            self.assertEqual(r.score, r.shared_bits + r.graph_bits + w*r.math_bits)
            self.assertEqual(8*len(r.blob), r.shared_bits + r.graph_bits + r.math_bits)
            np.testing.assert_array_equal(read_program(r.blob).dense().logits(x), source.logits(x))
            np.testing.assert_allclose(read_program(r.blob).logits(x), source.logits(x), atol=3e-6)
            prev = r
        self.assertEqual(prev.math_bits, 0)
        self.assertEqual(translate(prev.blob), translate(source))
        self.assertTrue(all(isinstance(a, Circuit) for l in read_program(prev.blob).layers for a in l))

    def test_exhaustive_small(self):
        # Independent enumeration of every contiguous partition, language
        # assignment and port order, with bias as a fourth input.
        for seed in (551, 552, 553):
            a = np.random.default_rng(seed).integers(-15,16,(4,13))
            net = DenseReLU((a[:-1].astype("f"),), (a[-1].astype("f"),))
            def exhaustive(x, price):
                if not len(x):
                    return 0
                cases = []
                for k in range(1,len(x)+1):
                    tail = exhaustive(x[k:], price)
                    cases.append(price*(1+4*k*x.shape[1])+tail)
                    vectors = [tuple(np.sign(col) * ((abs(col) >> p) & 1))
                               for p in range(4) for col in x[:k].T]
                    active = [i//x.shape[1] for i,v in enumerate(vectors) if any(v)]
                    span = max(active)-min(active)+1 if active else 0
                    for perm in itertools.permutations(range(k)):
                        prefixes = set()
                        for v in vectors:
                            path = ()
                            for j in perm:
                                if v[j]:
                                    path += ((j, int(v[j])),)
                                    prefixes.add(path)
                        cases.append(6 + 2*len(prefixes) + span*x.shape[1]+tail)
                return min(cases)
            for price in (0.25, 0.5, 1, 2, 4):
                r = translate(net, math_weight=price)
                self.assertEqual(r.score, 8*(13+exhaustive(a, price)))

    def test_real_orchestrator_and_no_label_fit(self):
        net = toy()
        rng = np.random.default_rng(731)
        t,s,c = [rng.normal(size=(n,8)) for n in (8,128,4096)]
        y = lambda x: net.logits(x)[:,0]
        w = WeightedTranslationWorker(net, math_weight=32)
        h = HASAOrchestrator(MissionSpec("egp", "match logit zero"), asa_worker=w,
                             X_train=t, y_train=y(t), X_screen=s, y_screen=y(s),
                             X_confirm=c, y_confirm=y(c))
        ev = h.run(max_cycles=1).evaluations[0]
        self.assertTrue(ev.accepted)
        self.assertEqual(ev.struct_bits_delta, 8*len(w.result.blob))
        self.assertEqual(ev.role, w.role)
        r = w.result
        w.run(t*3, -y(t), s, -y(s), c[::-1], cycle_idx=2)
        self.assertEqual(r, w.result)
        self.assertEqual(ev.confirm_mae, 0.)

    def test_reject_unsupported_input(self):
        for g,m in [(0,0),(-1,2),(1,np.nan),(np.inf,1)]:
            with self.assertRaises(ValueError):
                translate(toy(), graph_weight=g, math_weight=m)
        net = toy()
        net.weights[0][0,0] = -0.
        with self.assertRaises(ValueError):
            translate(net)


if __name__ == "__main__":
    unittest.main()
