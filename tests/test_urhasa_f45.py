import unittest
import json
from dataclasses import asdict
import numpy as np
from san.hasa.urhasa import UrHASA


class TestDiscovery(unittest.TestCase):
    def test_move_feature_and_abstain(self):
        groups = np.arange(24)
        x = np.ones((24,64,3))
        null = UrHASA.discover_f45(x,groups,seed=4)
        self.assertEqual(null.p,1.)
        self.assertIsNone(null.deficit(x[0]))
        for i in range(8):
            z=x.copy()
            z[:,8*i:8*(i+1),1]=4
            rule=UrHASA.discover_f45(z,groups,seed=4)
            self.assertEqual((rule.bins,rule.index),(8,i))
            self.assertTrue(rule.supported)
            self.assertTrue(rule.deficit(x[0]))
            self.assertFalse(rule.deficit(z[0]))
            self.assertEqual(rule,UrHASA.discover_f45(z,groups,seed=4))
        with self.assertRaises(ValueError):
            UrHASA.discover_f45(x,groups*0,seed=4)
        with self.assertRaises(ValueError):
            UrHASA.discover_f45(x*float('nan'),groups,seed=4)

    def test_json_roundtrip(self):
        x = np.ones((12,16,3))
        x[:,6:8,0] += 3
        a = UrHASA.discover_f45(x,np.arange(len(x)),seed=721)
        b = type(a).from_dict(json.loads(json.dumps(asdict(a))))
        self.assertEqual(a,b)
        self.assertEqual(a.measure(x[0]),b.measure(x[0]))
        self.assertFalse(b.deficit(x[0]))

    def test_pseudoreplication(self):
        g = np.arange(10)
        x = np.random.default_rng(241).normal(size=(10,16,2))
        x[:,4:6]+=3
        a=UrHASA.discover_f45(x,g,seed=911)
        b=UrHASA.discover_f45(np.repeat(x,4,0),np.repeat(g,4),seed=911)
        self.assertEqual(a,b)
