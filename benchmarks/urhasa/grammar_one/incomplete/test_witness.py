"""Read-only audits of the stored intervention ledger."""
from itertools import combinations
import unittest
import numpy as np
from .checkpoints import read


class Distinguish(unittest.TestCase):
    def test_minimal_witness(self):
        m=read('derived')['off']['model']
        baseline=[tuple(p['row']) for p in m['worlds'] if len(set(p['group']))==1]
        other=[tuple(p['row']) for p in m['worlds'] if len(set(p['group']))>1]
        self.assertEqual((len(baseline),len(other)),(2,92))
        for target in baseline:
            # A successful adaptive path on this target must separate it
            # from every setting permitted under the exceptional model.
            valid=[]
            for k in range(1,5):
                subsets=list(combinations(range(len(target)),k))
                valid.append(sum(all(any(target[i]!=row[i] for i in ix) for row in other)
                                  for ix in subsets))
            self.assertEqual(valid,[0,0,0,64])

    def test_readout(self):
        m=read('derived')['off']['model']
        outcomes=[]
        for bank in read('checkpoint')['records'].values():
            for w,t in zip(m['worlds'],bank['trials'],strict=True):
                baseline,_,b,c,d=t['profiles'][0]
                positive=all(v!=baseline for v in (b,c,d))
                self.assertEqual(positive,len(set(w['group']))==1)
                outcomes.append(positive)
        self.assertEqual((len(outcomes),sum(outcomes)),(752,16))
