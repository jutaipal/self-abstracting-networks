import unittest
import numpy as np
from san.hasa.neural_archive import DenseReLU
from san.hasa.switch_reader import contexts, decode, kernel
from san.hasa.urhasa import UrHASA,learn,Writer
from benchmarks.nonlinear_transfer.discover import encoder,table,NAND,source
from benchmarks.nonlinear_transfer.archive import Archive


def sample(seed):
    rng = np.random.default_rng(seed)
    weights = tuple(rng.normal(size=s).astype("f") for s in [(64,96),(96,64),(64,10)])
    weights[1][:2] = -0.
    return DenseReLU(weights,tuple(np.zeros(w.shape[1],"f") for w in weights),16)


class Transfers(unittest.TestCase):
    def test_writer(self):
        freq = np.ones(16)
        freq[[6,9]]=0
        a,b = source(freq),source(np.ones(16))
        w = UrHASA.fit(a,NAND,max_ops=5,budget=256).forward
        self.assertTrue(w.program.definitions)
        kept = Writer.decode(w.encode(),a,NAND)
        expanded = kept.transfer(b,max_ops=5,budget=256)
        self.assertEqual(sorted(table(expanded)),list(range(16)))
        self.assertEqual(table(expanded),table(learn(b,NAND,max_ops=5,budget=256)))

    def test_causality(self):
        n = sample(60)
        g = kernel(n,(2,1,3,6))
        s = np.where(np.signbit(n.weights[1]),1,-1)
        initial = contexts(g,s)
        s[40:] *= -1
        n.weights[1][40:] *= -1
        again = kernel(n,(2,1,3,6))
        np.testing.assert_array_equal(g,again)
        for x,y in zip(initial,contexts(again,s)):
            np.testing.assert_array_equal(x[:41],y[:41])

    def test_formats(self):
        pack = Archive([sample(71),sample(72)])
        put = encoder()
        for rule in [(0,0,0,0),(1,0,0,0),(2,1,3,7),(2,1,2,6)]:
            data = pack.pack(put,dict(rule=rule,prob=[128,136,140,148,173,195,224,255]),
                             extra=b"test",seed=0 if rule[0]==0 else 611)
            for v in (b"",data[:-1],data+b"x",b"BAD!"+data[4:]):
                with self.assertRaises(ValueError):
                    decode(v)

    def test_complement_kernel(self):
        n = sample(44)
        np.testing.assert_array_equal(kernel(n,(2,1,3,7)),kernel(n,(2,1,3,8)))
