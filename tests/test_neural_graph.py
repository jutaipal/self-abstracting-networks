"""Tests for neural graph conversion and byte-for-byte replay."""
import itertools
import unittest

import numpy as np

from san.hasa import DenseReLU, read_archive, read_sums, write_archive, write_sums
from san.hasa.neural_graph import SHIFT
from san.hasa.neural_archive import (
    _prefix_menu, _prefix_decode, _prefix_encode, _wrap, _general, _trits, _untrits,
)


class NeuralTests(unittest.TestCase):
    def test_float_special_values_and_all_palettes(self):
        a = np.array([0.,-0.,-1.,1.,1e-44,np.finfo(np.float32).max],np.float32)
        for spec in _prefix_menu(a):
            blob = _prefix_encode(a,spec)
            self.assertEqual(len(blob),spec[0])
            self.assertEqual(_prefix_decode(blob[1:],len(a)).tobytes(),a.tobytes())
        with self.assertRaises(ValueError):
            _prefix_decode(blob[1:-1],len(a))

    def test_all_trit_codes(self):
        w = np.array(list(itertools.product((-1,0,1),repeat=5)),np.int8)
        for n in range(w.size-4,w.size+1):
            arr = w.ravel()[:n]
            np.testing.assert_array_equal(_untrits(_trits(arr),n),arr)
        with self.assertRaises(ValueError):
            _untrits(bytes([243]),5)

    def test_float_forward(self):
        rng = np.random.default_rng(41)
        f = lambda *s: rng.normal(size=s).astype(np.float32)
        m = DenseReLU((f(5,17),f(17,4)),(f(17),f(4)),16)
        X = f(39,5)
        data,_ = write_archive(m)
        self.assertEqual(data,write_archive(read_archive(data))[0])
        for method in ("raw","zlib","xz"):
            for kind in range(3):
                b = _wrap(_general(m,kind),method)
                d = read_archive(b)
                self.assertEqual(m.logits(X).tobytes(),d.logits(X).tobytes())
                for invalid in (b[:-1],b+b"x"):
                    with self.assertRaises(ValueError):
                        read_archive(invalid)
        with self.assertRaises(ValueError):
            write_sums(m)

    def test_reuse_and_relu(self):
        # Two opposite branches encode |x0-x1+x2+x3| by ReLU.
        W = np.array([1,-1,1,1],np.int8)[:,None]*np.array([1,-1,1,-1],np.int8)
        m = DenseReLU((W,np.ones((4,1),np.int8)),(np.zeros(4,np.int32),np.zeros(1,np.int32)),2)
        X = np.array(list(itertools.product(range(-2,3),repeat=4)))
        expected = abs(X[:,0]-X[:,1]+X[:,2]+X[:,3])
        g,trace = write_sums(m,prices=SHIFT)
        self.assertGreaterEqual(g.layers[0].depth,2)
        self.assertEqual(trace["layers"][0]["steps"][3]["definitions"],0)
        self.assertLess(g.layers[0].additions,np.count_nonzero(W))
        for model in (m,g,g.restore(),read_archive(write_archive(m)[0]),read_sums(g.code())):
            np.testing.assert_array_equal(model.logits(X)[:,0],expected)
        with self.assertRaises(ValueError):
            read_sums(g.code()[:-1])
        with self.assertRaises(ValueError):
            read_sums(g.code()+b"x")

    def test_random_graph_roundtrip(self):
        for seed in range(12):
            rng = np.random.default_rng(81000+seed)
            w = rng.integers(-1,2,(11,17),dtype=np.int8)
            b = rng.integers(-25,25,17,dtype=np.int32)
            m = DenseReLU((w,),(b,),16)
            X = rng.integers(-20,20,(256,11))
            graph,trace = write_sums(m,prices=SHIFT)
            self.assertEqual(graph.code(),write_sums(graph.restore(),prices=SHIFT)[0].code())
            self.assertEqual(write_sums(m)[1]["prices"],(1.,))
            self.assertEqual(graph.code(),read_sums(graph.code()).code())
            np.testing.assert_array_equal(read_sums(graph.code()).logits(X),m.logits(X))
            for bill in trace["layers"][0]["steps"]:
                self.assertEqual(bill["math_bits"]+bill["graph_bits"],8*bill["bytes"])
            with self.assertRaises(OverflowError):
                graph.logits(np.full((1,11),2**62,dtype=np.int64))

    def test_call_prices_against_exhaustive_scores(self):
        from san.hasa.neural_graph import _best_pair
        rng = np.random.default_rng(59132)
        for price in (.5,1.,1.5,3.):
            for _ in range(10):
                U = rng.integers(-1,2,(8,13),dtype=np.int8)
                U[:2,:5] = 1
                options = []
                for i,j in itertools.combinations(range(8),2):
                    a,b = (price if k>=4 else 1. for k in (i,j))
                    for sign in (1,-1):
                        n = int(np.count_nonzero((U[i]!=0) & (U[i]==sign*U[j])))
                        if n>=2:
                            options.append((n*(a+b)-(a+b+n*price),n,-i,-j))
                i,j,sign,n = _best_pair(U,8,4,price,"calls")
                self.assertEqual(n,np.count_nonzero((U[i]!=0) & (U[i]==sign*U[j])))
                if max(options)[0]>=0:
                    self.assertEqual((n,-i,-j),max(options)[1:])

    def test_staged_call_prices(self):
        rng = np.random.default_rng(55)
        W = rng.integers(-1,2,(16,22),dtype=np.int8)
        net = DenseReLU((W,),(np.zeros(22,np.int32),))
        X = rng.integers(-22,23,(123,16))
        programs = []
        for prices in [(1.,)*5,(1.,.5,1.5,.5,1.),(1.,1.5,.5,1.5,1.)]:
            g,t = write_sums(net, prices=prices, pricing="calls", staged=True,
                             max_definitions=21)
            self.assertTrue(t["staged"])
            for step,bill in enumerate(t["layers"][0]["steps"]):
                self.assertLessEqual(bill["definitions"],(step*21+4)//5)
            self.assertEqual(g.restore().weights[0].tobytes(),W.tobytes())
            np.testing.assert_array_equal(read_sums(g.code()).logits(X),net.logits(X))
            programs.append(g.code())
        self.assertGreater(len(set(programs)),1)
        for kw in [dict(pricing="missing"), dict(pricing="calls",prices=(0.,))]:
            with self.assertRaises(ValueError):
                write_sums(net,**kw)

    def test_cardinality_and_domains(self):
        w = np.zeros((1,3),np.int8)
        m = DenseReLU((w,),(np.ones(3,np.int32),))
        X = np.arange(5)[:,None]
        g,_ = write_sums(m)
        np.testing.assert_array_equal(g.logits(X),m.logits(X))
        with self.assertRaises(ValueError):
            g.logits(X.astype(float))
        with self.assertRaises(ValueError):
            DenseReLU((w+2,),m.biases)
        with self.assertRaises(ValueError):
            write_sums(m,prices=(-1,))


if __name__ == "__main__":
    unittest.main()
