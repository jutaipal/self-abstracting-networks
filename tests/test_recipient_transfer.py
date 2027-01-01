"""Causality and independent sequential decoding of recipient predictions."""
import unittest

import numpy as np

from san.hasa import (DenseReLU, encode_recipient, decode_recipient, fit_recipient_gains,
                      encode_residual)
from san.hasa.recipient_transfer import _context, _encode_rows, _decode_rows
from san.hasa.residual_transfer import rounded


def example(planted=False,seed=5427):
    rng = np.random.default_rng(seed)
    a,b,c = (rng.normal(0,.2,(u,v)) for u,v in ((64,96),(96,64),(64,10)))
    if planted:
        z = rng.choice([-1.,1.],96)
        w = rng.choice([-1.,1.],64)
        b = .125*np.outer(z,w)
        a = .003*a+rng.normal(size=(64,1))*.12*z
        c = .003*c+w[:,None]*rng.normal(size=(1,10))*.12
    weights = tuple(x.astype(np.float32) for x in (a,b,c))
    return DenseReLU(weights,tuple(rng.normal(size=x.shape[1]).astype(np.float32)
                                   for x in weights),16)


class RecipientTests(unittest.TestCase):
    def same(self,m,n):
        self.assertEqual(m.divisor,n.divisor)
        for x,y in zip(m.weights+m.biases,n.weights+n.biases):
            self.assertEqual(x.shape,y.shape)
            self.assertEqual(x.tobytes(),y.tobytes())

    def test_no_future_information(self):
        rng = np.random.default_rng(81212)
        b = rng.integers(-500,500,size=(96,64))
        for l,d in zip(_context(b,11,0),(64,10)):
            self.assertFalse(np.triu(l).any())
            x = rng.integers(-450,450,size=(len(l),d))
            r,g = _encode_rows(x,l)
            np.testing.assert_array_equal(_decode_rows(r,l),x)
            np.testing.assert_array_equal(x[0],r[0])
            for cut in (1,13,len(l)-1):
                y = x.copy()
                y[cut:] = rng.integers(-500,500,size=y[cut:].shape)
                s,h = _encode_rows(y,l)
                np.testing.assert_array_equal((x-r)[:cut+1],(y-s)[:cut+1])
                np.testing.assert_array_equal(g[:cut+1],h[:cut+1])

    def test_compact_nonsquare_context(self):
        # RC-01: both neighbour contractions must use the feature dimension.
        from benchmarks.recipient_transfer.decoder import decode
        x = example()
        for p in (9,11,14):
            for exact in (False,True):
                data,_ = encode_recipient(x,p,exact=exact)
                self.same(decode(data),x if exact else rounded(x,p))
                self.same(decode(data),decode_recipient(data))

    def test_zero_context(self):
        x = example()
        x.weights[1].fill(0.)
        b,t = encode_recipient(x)
        self.same(decode_recipient(b),rounded(x,11))
        self.assertEqual(len(b),len(encode_residual(x,11)[0])+6)
        self.assertFalse(any(t["layers"][0]["gains"]))

    def test_roundtrip(self):
        x = example()
        x.weights[2][:3,0] = [-0.,1.e-37,-.5]
        for mask,shuffle in ((1,0),(2,0),(3,0),(3,2),(3,157)):
            for gains in (None,(10,16)):
                for exact in (True,False):
                    b,r = encode_recipient(x,11,sides=mask,shuffle=shuffle,gains=gains,exact=exact)
                    self.same(decode_recipient(b),x if exact else rounded(x,11))
                    self.assertEqual(len(b),r["bytes"])
                    self.assertEqual(b,encode_recipient(x,11,sides=mask,shuffle=shuffle,
                                                        gains=gains,exact=exact)[0])

    def test_planted_transfer(self):
        x = example(True)
        a = encode_recipient(x)[0]
        self.assertLess(len(a),len(encode_residual(x,11)[0]))
        self.assertLess(len(a),len(encode_recipient(x,shuffle=11)[0]))
        self.same(decode_recipient(a),rounded(x,11))

    def test_extremes_and_invalid(self):
        x = example()
        for w in x.weights:
            w[:] = np.where(w>=0,4000.,-4000.)
        blob,_ = encode_recipient(x,gains=fit_recipient_gains([x]))
        self.same(decode_recipient(blob),x)
        for bad in (b"",b"xxxx"+blob[4:],blob[:-1],blob+b"x",blob[:20]+b"X"+blob[21:]):
            with self.assertRaises(ValueError):
                decode_recipient(bad)
        for args in (dict(sides=0),dict(shuffle=199),dict(gains=(32,0))):
            with self.assertRaises(ValueError):
                encode_recipient(x,**args)


if __name__=="__main__":
    unittest.main()
