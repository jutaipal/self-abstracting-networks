"""Score-only prediction, independent exact reconstruction and input isolation."""
from pathlib import Path
import json
import unittest
import numpy as np
from benchmarks.part_residuals.archive import compiler,direct,emit,tails
from benchmarks.part_residuals.dictionary import restore,matrix
from benchmarks.part_residuals.calibrate import build
from san.hasa.logit_stream import decode
from san.hasa.part_rule import predict

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/part_residuals/results"


class Parts(unittest.TestCase):
    def test_dictionary(self):
        saved = json.loads((ROOT/"dictionary.json").read_text())
        terms = restore(ROOT)
        self.assertEqual(json.loads(json.dumps(sum(terms.values(),[]))),saved["terms"])
        self.assertEqual(len(terms),3)

    def test_word_patterns(self):
        put = compiler()
        rng = np.random.default_rng(6)
        v = rng.integers(0,2**32,size=(2,357,10),dtype=np.uint32).view(np.float32)
        v[0,0,:7] = [0.,-0.,np.inf,-np.inf,1.e-45,3.e38,-3.e38]
        for k in (1,17,255):
            mean = rng.normal(size=v.shape)
            code = emit(put,v,mean,k,tails(v))
            self.assertEqual(decode(code,mean).tobytes(),v.tobytes())

    def test_wire(self):
        put = compiler()
        rng = np.random.default_rng(392)
        target = rng.normal(size=(3,7,10)).astype("f")
        stream = direct(put,target)
        self.assertEqual(decode(stream).tobytes(),target.tobytes())
        for bad in (stream+b"x",stream[:-1],b"!",b"XXXX"+stream[4:]):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_intercept(self):
        rng = np.random.default_rng(3)
        p = rng.normal(size=(2,53,2,10)).astype("f")
        y = rng.normal(size=(2,53,10)).astype("f")
        for mode in (0,1,2):
            terms = [("*",0,1)] if mode else []
            rule = build(p,y,terms,mode,.03)
            val = predict(rule,p)
            np.testing.assert_allclose(val.mean(1),y.astype(float).mean(1),rtol=0,atol=1.e-6)
            z = p.copy()
            z[0,1:] = 0.
            z[1] = 1.
            np.testing.assert_array_equal(val[0,0],predict(rule,z)[0,0])
            with self.assertRaises(ValueError):
                predict(rule[:-1],p)

    def test_two_parts_only(self):
        rng = np.random.default_rng(847)
        p = rng.normal(size=(2,100,2,10)).astype("f")
        target = (p.sum(2)+.5*p[:,:,0]*p[:,:,1]).astype("f")
        fresh = rng.normal(size=(2,90,2,10)).astype("f")
        truth = fresh.sum(2)+.5*fresh[:,:,0]*fresh[:,:,1]
        lin = predict(build(p,target,[],2,.003),fresh)
        both = predict(build(p,target,[("*",0,1)],1,.003),fresh)
        self.assertLess(np.linalg.norm(truth-both),.25*np.linalg.norm(truth-lin))
