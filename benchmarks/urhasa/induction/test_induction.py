"""Regression tests for separation, causal masking, extrapolation and controls."""
from collections import Counter
from itertools import product
import json
import unittest

import torch

from world import SEEDS, SEEN, dataset, digest, code, ASK, target, swap
from neural import encoded, load, SEP, START_Y
from score import frozen, DEST, paired
from verify import audit_raw, verify_operations
from san.hasa.urhasa.induction import induce, rewrites, suggest


class Study(unittest.TestCase):
    def test_other_function(self):
        # An order-sensitive prefix parity transduction with no carry labels.
        def transform(w):
            result = []
            bit = 0
            for c in w:
                bit ^= c
                result.append(bit)
            return tuple(result)
        train = tuple((x,transform(x)) for n in range(1,4) for x in product((0,1),repeat=n))
        found = rewrites(train)
        self.assertTrue(found)
        for w in product((0,1),repeat=8):
            self.assertEqual({f(w) for f in found},{transform(w)})

    def test_empty_unseen_and_recoding(self):
        seed = SEEDS[0]
        m = frozen(seed,2)
        t,d,l,lsf = code(seed,2)
        self.assertIsNone(m.predict((t['V'],999)))
        self.assertIsNone(m.predict(()))
        samples = dataset(seed,'train')
        variant = [(tuple(91-v for v in x),tuple(200-k for k in y)) for x,y in samples[::-1]]
        f,status = induce(variant)
        self.assertEqual(status,'ok')
        for x,y in dataset(seed,'new20'):
            self.assertEqual(f.predict(tuple(91-v for v in x)),tuple(200-k for k in y))

    def test_neural_mask(self):
        m = load(SEEDS[0])
        with torch.no_grad():
            x = torch.tensor([[2,0,1,SEP,START_Y,START_Y+1],
                              [2,0,1,SEP,START_Y+2,START_Y+4]])
            z = m(x)
            torch.testing.assert_close(z[0,:4],z[1,:4])
            torch.testing.assert_close(z[:,:4],m(x[:,:4]),atol=2.e-5,rtol=2.e-5)
            self.assertFalse(torch.equal(z[0,4:],z[1,4:]))

    def test_shuffle_and_anchors(self):
        for seed in SEEDS:
            for r in (2,3):
                train = dataset(seed,'train',r)
                self.assertEqual(train,dataset(seed,'train',r,'counter'))
                def bundles(examples):
                    a = [y for x,y in examples]
                    return Counter(tuple(a[i:i+8]) for i in range(0,len(a),8))
                self.assertEqual(bundles(train),bundles(dataset(seed,'train',r,'null')))
                rec = json.loads((DEST/f'{seed}_{r}_rules.json').read_text())
                self.assertEqual(rec['observed']['hash'],digest(train))
                for k in ('null','comparison_only','fixed'):
                    self.assertIsNone(rec[k]['program'])
                if r==3:
                    self.assertIsNone(rec['matched']['program'])
                    self.assertIsNone(rec['observed']['program'])
                    choices = suggest(train)
                    self.assertEqual(len(choices),2)
                    for q in choices:
                        self.assertEqual((q['candidates'],q['worst'],q['n']),(6,1,10))

    def test_exhaustive_short_strings(self):
        m = frozen(SEEDS[1],2)
        t,d,l,b = code(SEEDS[1])
        for n in range(5):
            for a in product('XYZ',repeat=n):
                for q in (*ASK,'EFEEEU','EEEFV','FEEFA','FEFEFB'):
                    x = tuple(t[k] for k in tuple(q)+a)
                    y = target(q,a.count('X'),a.count('Y'),d,l,b)
                    self.assertEqual(m.predict(x),y)

    def test_results(self):
        for s in SEEDS:
            load(s)
            for r in (2,3):
                audit_raw(s,r)
                rec = verify_operations(s,r,frozen(s,r))
                self.assertEqual(rec['universal_readouts'],2)
        self.assertEqual(paired([0]*6),1)
        self.assertEqual(paired([1]*6),2/64)


if __name__=='__main__':
    unittest.main()
