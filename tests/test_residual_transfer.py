"""Check rate, reconstruction, hierarchy and a genuine reuse positive control."""
import unittest
import numpy as np

from san.hasa import (DenseReLU, HiddenOrder, decode_residual, donor_template,
                      encode_residual)
from san.hasa.residual_transfer import rounded, split_residual, join_residual


def sample(seed=8134):
    rng = np.random.default_rng(seed)
    shapes = ((64,96),(96,64),(64,10))
    w = tuple(rng.normal(0,.2,s).astype(np.float32) for s in shapes)
    b = tuple(rng.normal(0,.05,s[1]).astype(np.float32) for s in shapes)
    return DenseReLU(w,b,16)


def signs(m):
    return tuple(np.where(w>=0,1,-1) for w in m.weights)


class ResidualTests(unittest.TestCase):
    def equal(self,x,y):
        self.assertEqual(x.divisor,y.divisor)
        self.assertEqual(len(x.weights),len(y.weights))
        for a,b in zip(x.weights+x.biases,y.weights+y.biases):
            self.assertEqual(a.shape,b.shape)
            self.assertEqual(a.tobytes(),b.tobytes())

    def test_lifting(self):
        x = np.arange(-128,128,dtype=np.int32).reshape(64,4)
        bands = split_residual(x)
        np.testing.assert_array_equal(join_residual(bands),x)
        for j in range(5):
            z = join_residual(bands,j)
            np.testing.assert_array_equal(z,np.repeat(z[::16>>j],16>>j,axis=0))

    def test_ordered_roundtrip(self):
        rng = np.random.default_rng(304)
        x = sample()
        x.weights[0][:3,0] = [-0.,1.e-30,-1.e-8]
        p = HiddenOrder((rng.permutation(96),rng.permutation(64)))
        for mode in ("tree","direct","auto"):
            for exact in (False,True):
                b,t = encode_residual(x,11,signs(sample(343)),p,layout=mode,exact=exact)
                self.assertEqual(t["order"],100)
                self.assertEqual(len(b),t["bytes"])
                self.equal(decode_residual(b),x if exact else rounded(x,11))
                self.equal(decode_residual(b,planes=26),rounded(x,11))
                self.assertEqual(b,encode_residual(x,11,signs(sample(343)),p,
                                                    layout=mode,exact=exact)[0])

    def test_planted(self):
        base = sample()
        prototype = tuple((w*.125).astype(np.float32) for w in signs(base))
        donors = [DenseReLU(prototype,base.biases,16)]*4
        book = donor_template(donors)
        x = DenseReLU(tuple(w+.005*r for w,r in zip(prototype,base.weights)),base.biases,16)
        p = HiddenOrder((np.arange(96),np.arange(64)))
        b,info = encode_residual(x,11,book,p)
        wrong,_ = encode_residual(x,11,signs(sample(234)),p)
        local,_ = encode_residual(x,11)
        self.assertLess(len(b),min(len(wrong),len(local)))
        self.equal(decode_residual(b),rounded(x,11))
        for w,t in zip(decode_residual(b,base_only=True).weights,prototype):
            np.testing.assert_allclose(w,t,atol=.001,rtol=0)

    def test_progression(self):
        x = sample()
        b,_ = encode_residual(x,11,signs(sample(98)),layout="direct")
        q = rounded(x,11)
        def error(y):
            return sum(float(np.sum((u-v)**2)) for u,v in zip(y.weights,q.weights))
        losses = [error(decode_residual(b,base_only=True))]
        losses.extend(error(decode_residual(b,planes=k)) for k in range(13))
        self.assertTrue(np.all(np.diff(losses)<=0))
        self.assertEqual(losses[-1],0)

    def test_zero_and_invalid(self):
        x = sample()
        for w in x.weights:
            w.fill(0)
        b,_ = encode_residual(x,12)
        self.equal(decode_residual(b),x)
        for bad in (b[:-1],b[:10],b+b"x",b"X"+b[1:]):
            with self.assertRaises(ValueError):
                decode_residual(bad)
        with self.assertRaises(ValueError):
            encode_residual(x,12,x.weights)


if __name__=="__main__":
    unittest.main()
