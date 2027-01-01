"""Synthetic adversaries plus locked score-only receipts. No external audio required."""
import unittest
import json
import numpy as np

from benchmarks.urhasa.voice.multisinger.phrases.analysis import FREQ,BINS,HERE
from benchmarks.urhasa.voice.multisinger.phrases.fit import check_split
from benchmarks.urhasa.voice.multisinger.phrases.external import fresh,validate_independence
from benchmarks.urhasa.voice.multisinger.phrases.score import scenarios,clock
from benchmarks.urhasa.voice.multisinger.phrases.rollback import packet,recover,unpack,WIDTH,LEVELS
from benchmarks.urhasa.voice.multisinger.phrases.judge import observations


class TestGenerated(unittest.TestCase):
    def test_grid_end(self):
        self.assertEqual(len(FREQ),513)
        self.assertEqual((BINS[0],BINS[-1]),(0,512))
        self.assertTrue(np.all(np.diff(BINS)>0))
        np.testing.assert_array_equal(FREQ[BINS][[0,-1]],[0.,8000.])

    def test_source_disjoint(self):
        full={'first':dict(bank='1'),'second':dict(bank='2'),'third':dict(bank='1')}
        subset={'first':full['first'],'third':full['third']}
        check_split(full,subset,'2')
        for bad in [dict(first=full['second'],third=full['third']),full,{'second':full['second']},{}]:
            with self.assertRaises(ValueError):
                check_split(full,bad,'2')
        with self.assertRaises(ValueError):
            validate_independence(['a','b'],['b','c'])
        with self.assertRaises(ValueError):
            validate_independence(['a','a'],['c'])

    def test_no_score_replay(self):
        tags=json.loads((HERE/'alignment.json').read_text())
        cases=list(scenarios())+list(fresh())
        self.assertEqual(len(cases),5)
        self.assertEqual(len(set(tuple(s['midi']) for s in cases)),5)
        self.assertEqual(len(set(tuple(s['cv']) for s in cases)),5)
        for s in cases:
            self.assertTrue(all(s['cv']!=r['cv'] for r in tags.values()))
            self.assertEqual(len(set(x[0] for x in s['cv']))>1,True)
            self.assertEqual(len(s['t']),len(s['midi']))
            self.assertEqual(len(s['cv']),len(s['midi']))

    def test_lossless_generated_state(self):
        rng=np.random.default_rng(50011)
        y=rng.normal(size=(201,WIDTH))
        base=y.astype('<f8').tobytes()
        size=len(base)
        for mode,k in LEVELS:
            p=packet(base,y,mode,k)
            self.assertLess(len(p.payload),size)
            size=len(p.payload)
            self.assertEqual(recover(p.payload,p.detail),base)
            self.assertEqual(unpack(p.payload,k,len(y)).shape,y.shape)
            with self.assertRaises(ValueError):
                recover(p.payload+b'x',p.detail)

    def test_exclude_incomplete_and_syllabic_n(self):
        x=np.random.default_rng(58).integers(-10000,10000,16000,dtype=np.int16)
        i,c,v=observations(x,dict(t=[.10,.40,.62,.99],cv=['ka','N','mi','ka']))
        self.assertEqual(list(i),[2])

    def test_machine_cannot_authorise_phrases_from_pitch(self):
        g=json.loads((HERE/'generation.json').read_text())
        self.assertEqual(len(g['render']),5)
        for r in g['render']:
            self.assertTrue(r['states']['vowel']['failed'])
            self.assertNotEqual(r['selected']['kept'],'vowel')
        self.assertEqual(sum(p['selected']['kept'] is not None for p in g['render']),3)
        self.assertEqual(sum(p['pitch_only']['kept']=='vowel' for p in g['render']),4)

    def test_rotate_preserves_standalone_nasal(self):
        from benchmarks.urhasa.voice.multisinger.phrases.external import rotate_onsets
        self.assertEqual(rotate_onsets(['na','N','si','pu']),['pa','N','bi','ru'])
        with self.assertRaises(ValueError):
            rotate_onsets(['za'])
