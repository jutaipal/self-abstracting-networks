import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from .vela import Vela, ORIGINAL, LEXICON, HERE
from .controls import Controls
from .feedback import approximation,engine,pitch,utter
from .transfer import motion_only,render


class TestVela(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = Vela.load()
        cls.old = Controls.load(HERE/'results/bank.json')

    def test_pitch_estimate(self):
        t = np.arange(16000)/16000
        for hz in (127.,146.,220.):
            self.assertAlmostEqual(pitch(np.sin(2*np.pi*hz*t)),hz,delta=.2)

    def test_rank_prefix(self):
        rng = np.random.default_rng(79307)
        x = rng.normal(size=(5,48))
        np.testing.assert_allclose(approximation(x,4),x,atol=1e-12)
        self.assertTrue(np.all(np.diff([np.linalg.norm(approximation(x,r)-x)
                                        for r in range(5)])<=0))

    def test_rollback_and_no_vowel_crosstalk(self):
        old = engine(self.old)
        reset = engine(self.full.rollback())
        motion = engine(motion_only(self.full))
        live = Vela.for_singing()
        self.assertEqual(live.source,ORIGINAL)
        self.assertEqual(len(live.rounds),0)
        np.testing.assert_array_equal(live.motion,self.full.motion)
        for v in LEXICON:
            for k in (53,61):
                x = render(old,k,.4,v,'')
                np.testing.assert_array_equal(x,render(motion,k,.4,v,''))
        for initial in ('l','r','m','w','sh'):
            x = render(old,59,.37,'a',initial)
            np.testing.assert_array_equal(x,render(reset,59,.37,'a',initial))
        with self.assertRaises(ValueError):
            self.full.rollback(99)

    def test_fallback(self):
        full = engine(self.full)
        base = engine(None)
        self.assertEqual(self.full.source_settings(['s'],'ah'),ORIGINAL)
        for lyric in ('sha','bright'):
            np.testing.assert_array_equal(base.synthesize_note(57,.36,lyric=lyric)[0],
                                          full.synthesize_note(57,.36,lyric=lyric)[0])

    def test_paired_controls(self):
        for controller in [self.full,motion_only(self.full)]:
            synth = engine(controller)
            for a,b in [('l','r'),('m','w')]:
                x = utter(synth,'a',193.,a)
                y = utter(synth,'a',193.,b)
                self.assertGreater(float(np.linalg.norm(x-y)),.01)
                np.testing.assert_array_equal(x,utter(synth,'a',193.,a))

    def test_bank_replay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'v.json'
            self.full.save(p)
            copy = Vela.load(p)
            self.assertEqual(copy.source,self.full.source)
            np.testing.assert_array_equal(utter(engine(copy),'i',175,'m'),
                                          utter(engine(self.full),'i',175,'m'))
        with self.assertRaises(ValueError):
            Vela(source=(.25,1.,999))
