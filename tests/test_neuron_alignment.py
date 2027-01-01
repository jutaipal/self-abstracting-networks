"""Functional matching, reversible address coding and transferred positive controls."""
import itertools
import unittest
import numpy as np

from san.hasa import (DenseReLU, HiddenOrder, align_neurons, decode_ordered,
                      encode_ordered, fixed_grid, TransferSession, literal_pairs)
from san.hasa.neuron_alignment import response_signatures


def sample():
    rng = np.random.default_rng(172)
    W = tuple(rng.normal(0,.18,(a,b)).astype(np.float32)
              for a,b in ((32,96),(96,64),(64,10)))
    net = DenseReLU(W,tuple(np.zeros(w.shape[1],np.float32) for w in W))
    p = HiddenOrder(tuple(rng.permutation(n) for n in (96,64)))
    x = rng.normal(size=(256,32)).astype(np.float32)
    return net,p,x


class AlignmentTests(unittest.TestCase):
    def test_known_relabeling_and_tree_recovery(self):
        net,p,x = sample()
        shuffled = p.apply(net)
        np.testing.assert_allclose(net.logits(x),shuffled.logits(x),atol=2.e-5,rtol=0.)
        aligned,m = align_neurons(net,shuffled,x)
        self.assertEqual(m,p.inverse())
        for a,b in zip(net.weights+net.biases,aligned.weights+aligned.biases):
            self.assertEqual(a.tobytes(),b.tobytes())
        first = TransferSession(net,fixed_grid())
        second = TransferSession(aligned,fixed_grid())
        for _ in range(4):
            self.assertEqual(first.advance().code(),second.advance().code())

    def test_joint_order_code(self):
        seen = set()
        for a in itertools.permutations(range(3)):
            for b in itertools.permutations(range(4)):
                order = HiddenOrder((a,b))
                seen.add(order.code())
                self.assertEqual(HiddenOrder.decode(order.code(),(3,4)),order)
        self.assertEqual(len(seen),144)
        for bad in (b"",bytes([144]),bytes([0,0])):
            with self.assertRaises(ValueError):
                HiddenOrder.decode(bad,(3,4))
        net,p,x = sample()
        self.assertEqual(p.bits,795)
        self.assertEqual(len(p.code()),100)
        self.assertEqual(HiddenOrder.decode(p.code(),(96,64)),p)

    def test_standalone_model(self):
        net,p,x = sample()
        m = p.apply(net)
        for g in (TransferSession(m,fixed_grid()).advance(),literal_pairs(m)):
            b = encode_ordered(g,p)
            self.assertEqual(len(b),len(g.code())+101)
            decoded,r = decode_ordered(b)
            self.assertEqual(r,p)
            self.assertEqual(g.code(),decoded.code())
            np.testing.assert_array_equal(decoded.logits(x),g.logits(x))
            for bad in (b"",b[:100],b[:-1],b+b"x"):
                with self.assertRaises(ValueError):
                    decode_ordered(bad)
            self.assertIsNone(decode_ordered(encode_ordered(g))[1])

    def test_time_export_with_mixed_seed_and_label(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from benchmarks.aligned_transfer.study import save_timings
        with TemporaryDirectory() as d:
            path = Path(d)/"times.json"
            save_timings(path,{"prepare":123,75201:{"aligned":456}})
            self.assertEqual(json.loads(path.read_text()),
                             {"prepare":123,"75201":{"aligned":456}})

    def test_constant_and_invalid_probes(self):
        net,_,x = sample()
        sig = response_signatures(net,np.zeros_like(x))
        self.assertTrue(all(np.all(a==0) for pair in sig for a in pair))
        with self.assertRaises(ValueError):
            response_signatures(net,x[:1])
        with self.assertRaises(ValueError):
            HiddenOrder(((0,0),))
        with self.assertRaises(ValueError):
            HiddenOrder(((0,1),)).apply(net)


if __name__=="__main__":
    unittest.main()
