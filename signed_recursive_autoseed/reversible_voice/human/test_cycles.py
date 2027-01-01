"""Regression checks with the frozen human data. No source checkout needed."""
import hashlib
import json
import unittest
import numpy as np

from .cycles import encode, Packet, restore, analysis, keep_detail, pcm, RANKS
from .edit import HERE, VOWELS, edit, SR
from .pilot import tone


class HumanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=HERE/'results'
        cls.blob=(cls.root/'voice.npz').read_bytes()
        cls.detail=(cls.root/'voice.delta').read_bytes()
        cls.source=restore(cls.blob,cls.detail)
        cls.packet=Packet.load(cls.blob)
        with np.load(cls.root/'palette.npz',allow_pickle=False) as p:
            cls.palette={v:p[v] for v in VOWELS}

    def test_lossless(self):
        m=analysis(self.source)
        for rank in RANKS:
            blob=encode(m,rank)
            delta=keep_detail(self.source,blob)
            np.testing.assert_array_equal(restore(blob,delta),self.source)
        with self.assertRaises(ValueError):
            restore(encode(m,3),self.detail)

    def test_pitch_clock(self):
        f=tone(self.source/32768.)
        for steps in (-3,0,4):
            y=self.packet.render(steps)
            self.assertEqual(len(y),len(self.source))
            self.assertLess(abs(1200*np.log2(tone(y)/f)-100*steps),5)
        with self.assertRaises(ValueError):
            self.packet.render(12)

    def test_repeat_and_identity(self):
        y=edit(self.packet,self.palette,'a','i')
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(y,edit(self.packet,self.palette,'a','i'))
        old=edit(self.packet,self.palette,'a','a')
        self.assertGreater(np.linalg.norm(old-y),1.)
        np.testing.assert_array_equal(old,edit(self.packet,{},'a','a'))
        with self.assertRaises(ValueError):
            edit(self.packet,self.palette,consonant='m')

    def test_silence(self):
        with self.assertRaises(ValueError):
            analysis(np.zeros(SR,dtype='<i2'))

    def test_blind_trial(self):
        key=(self.root/'key.json').read_bytes()
        self.assertEqual(hashlib.sha256(key).hexdigest(),(self.root/'blind.sha256').read_text().strip())
        trial=json.loads(key)['trials']
        truth=[t['onset']+t['vowel'] for t in trial]
        report=json.loads((self.root/'judgment.json').read_text())
        self.assertEqual(truth,sum(report['closed'],[]))
        self.assertEqual(len(truth),16)
        self.assertTrue(all(t['source']!=t['vowel'] for t in trial))


if __name__=='__main__':
    unittest.main()
