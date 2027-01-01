"""Regressions for empirical correction synthesis, controls and wire format."""
from pathlib import Path
import unittest
import numpy as np
from san.hasa.interaction_reader import features,context,causal,decode,gram,SHAPES
from san.hasa.neural_archive import DenseReLU
from benchmarks.nonlinear_transfer.discover import encoder
from benchmarks.continuous_transfer.induce import unpack,apply,find,OPS
from benchmarks.continuous_transfer.calibrate import covariates
from benchmarks.continuous_transfer.storage import Collection
from benchmarks.continuous_transfer.intervene import assay,edits
from benchmarks.continuous_transfer.location import permutations

HERE = Path(__file__).resolve().parents[1]/"benchmarks/continuous_transfer/results"


def model():
    rng = np.random.default_rng(935)
    params = tuple((rng.normal(size=s)*0.1).astype("f") for s in SHAPES)
    params[2][0,0] = -0.
    return DenseReLU(params,tuple(rng.normal(size=s[1]).astype("f") for s in SHAPES),16)


class Continuous(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = unpack((HERE/"writer.txt").read_text().strip())

    def test_synthesis_and_grid(self):
        x,y,r = np.indices((7,7,7)).reshape(3,-1)-3
        target = np.maximum(x+r,0)-y
        np.testing.assert_array_equal(apply(self.program,1,x,y,r),target)
        np.testing.assert_array_equal(apply(self.program,0,x,y),np.maximum(x,0)-y)
        table = np.column_stack([x,y,r,target])
        self.assertIsNone(find(table,OPS.ops,2)["term"])

    def test_symmetry(self):
        rng = np.random.default_rng(307)
        x = rng.integers(0,17,(24,64))
        a = rng.random(64)<0.25
        net = model()
        p = assay(net,x,a,self.program)[0]
        q = assay(net,x,~a,self.program)[0]
        for k in p:
            np.testing.assert_allclose(p[k],q[k],rtol=0,atol=1.e-10)

    def test_zero_dose(self):
        h = np.arange(8).reshape(2,4).astype(float)
        changes = edits(h,h,np.zeros_like(h))
        for k in ("matched_local","matched_carry"):
            self.assertFalse(changes[k].any())

    def test_exact_conditioning(self):
        x = np.random.default_rng(308).integers(0,17,(357,64))
        mask = np.arange(64)%3==1
        p = permutations(x,352)
        np.testing.assert_array_equal(np.sort(p,axis=1),np.tile(np.arange(64),(len(x),1)))
        for i in range(17):
            np.testing.assert_array_equal(((x==i)&mask).sum(1),((x==i)&mask[p]).sum(1))

    def test_earlier_signs_only(self):
        for j in range(3):
            net = model()
            w = net.weights[j+1]
            g = causal(gram(list(features(net,2))[j]),43001)
            a = context(g,np.where(np.signbit(w),1,-1))
            w[10:] *= -1
            g2 = causal(gram(list(features(net,2))[j]),43001)
            np.testing.assert_array_equal(g,g2)
            b = context(g2,np.where(np.signbit(w),1,-1))
            for t,u in zip(a,b):
                np.testing.assert_array_equal(t[:11],u[:11])

    def test_roundtrip(self):
        net = model()
        data = Collection([net])
        put = encoder()
        for mode in (0,1,2):
            f = covariates(net,mode,self.program)
            blob = data.pack(put,mode,[128,136,155,170,195,210,247,255],[f],b"ok",41001)
            restored, = decode(blob)
            for a,b in zip(net.weights+net.biases,restored.weights+restored.biases):
                self.assertEqual(a.tobytes(),b.tobytes())
            for bad in (blob[:-1],blob+b"x",b"BAD!"+blob[4:],b""):
                with self.assertRaises(ValueError):
                    decode(bad)
