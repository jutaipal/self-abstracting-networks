import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.special import expit

from ..hasa_singer import HASASingingEngine, DEFAULT_WEIGHTS_PATH
from .model import Hierarchy, frames
from .refit import RESULTS, rebuild
from .controls import Controls
from .numpy_v4 import load
from .pilot import blocked_null
from .data import SINGERS, VOICES, WORDS


class TestVoice(unittest.TestCase):
    def test_splits(self):
        tr,dev,te = (set(v.split()) for v in SINGERS.values())
        self.assertFalse((tr&dev)|(te&(tr|dev)))
        self.assertTrue(set(VOICES['test']).isdisjoint(VOICES['train']+VOICES['dev']))
        words = [w for s in WORDS.values() for rhyme in s for w in rhyme.split()]
        self.assertEqual(len(words),len(set(words)))

    def test_roundtrip_and_reversal(self):
        with np.load(RESULTS/'onset_train.npz',allow_pickle=False) as z:
            h = Hierarchy().fit(z['x'],z['dev'])
        with np.load(RESULTS/'onset_test.npz',allow_pickle=False) as z:
            x = z['x']
        packet = h.encode(x,retain=True)
        y = h.decode(packet)
        np.testing.assert_allclose(h.decode(packet,restore=True),x,rtol=0,atol=1e-12)
        self.assertGreater(np.linalg.norm(h.decode(packet,depth=0)-y),1e-4)
        self.assertGreater(np.linalg.norm(h.decode(packet,rank=0,depth=0)-y),1e-4)
        # Full prediction must not inspect saved residuals, even after rollback.
        packet.detail.fill(np.nan)
        np.testing.assert_array_equal(h.decode(packet),y)
        self.assertIsNone(h.encode(x).detail)
        with self.assertRaises(ValueError):
            h.decode(h.encode(x),restore=True)

    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'bank.json'
            rebuild().save(p)
            self.assertEqual(p.read_bytes(),(RESULTS/'bank.json').read_bytes())

    def test_constant_null(self):
        z = np.ones((12,3,4))
        h = Hierarchy().fit(z,z)
        self.assertEqual(h.audit['splits'],0)
        np.testing.assert_array_equal(h.project(z),z)
        with self.assertRaises(ValueError):
            frames(np.zeros(2048),True)

    def test_permutation(self):
        y = np.array(list('abab'))
        self.assertEqual(blocked_null(y,y,np.array([0,0,1,1]),['a','b']),.25)
        self.assertEqual(blocked_null(y,y,np.array([0,0,0,0]),['a','b']),.5)

    def test_cpu_residual_against_direct_convolution(self):
        x = np.random.default_rng(72013).normal(size=(1,51,24)).astype('f')
        expected = x.astype(float)
        with ZipFile(DEFAULT_WEIGHTS_PATH) as z:
            for i,(d,k,out) in enumerate(((1,5,80),(2,5,80),(1,3,48))):
                w,b = [np.frombuffer(z.read('hasa_vocal_residual_v4/data/'+str(j)),'<f4')
                       for j in (2*i,2*i+1)]
                w = w.reshape(out,-1,k)
                prev = expected
                expected = np.zeros((1,out,24))
                for t in range(24):
                    expected[0,:,t] = b
                    for j in range(k):
                        a = t+d*(j-k//2)
                        if 0<=a<24:
                            expected[0,:,t] += w[:,:,j]@prev[0,:,a]
                if i<2:
                    expected *= expit(expected)
        np.testing.assert_allclose(load(DEFAULT_WEIGHTS_PATH)(x),.45*np.tanh(expected),atol=2e-6)

    def test_onset_pairs_and_fallback(self):
        old = HASASingingEngine(numpy_inference=True)
        new = HASASingingEngine(numpy_inference=True,learned_voice=Controls.load(RESULTS/'bank.json'))
        def audio(engine,name):
            return engine.synthesize_note(57,.36,lyric=name,seed=9741)[0]
        for left,right in (('la','ra'),('ma','wa')):
            np.testing.assert_array_equal(audio(old,left),audio(old,right))
            self.assertGreater(np.linalg.norm(audio(new,left)-audio(new,right)),.01)
        for token in ('sa','sha','bright'):
            np.testing.assert_array_equal(audio(old,token),audio(new,token))
        np.testing.assert_array_equal(audio(new,'ma'),audio(new,'ma'))


if __name__=='__main__':
    unittest.main()
