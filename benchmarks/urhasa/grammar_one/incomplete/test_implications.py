"""Check the compact law on all relations and the ambiguity at four operations."""
from itertools import combinations,permutations,product
import unittest
import numpy as np
from sharing.blind import pack,proj
from .checkpoints import read
from .acquire import digest
from .implications import CLAUSES,four


class WorkingLaws(unittest.TestCase):
    def test_exact_logic(self):
        result=read('implications')
        self.assertEqual(len(CLAUSES),333)
        for name,rec in result['experiments'].items():
            for arm in ('off','on'):
                label=rec[arm]['report']['selected']
                keep=rec['conclusions'][label]
                self.assertEqual(len(keep),183)
                accepted=[]
                for bits in product((0,1),repeat=9):
                    ok=all(bits[h] or not all(bits[p] for p in body)
                           for body,h in (result['clauses'][i] for i in keep))
                    if ok:
                        accepted.append(bits)
                partitions={tuple(int(a==b) for a in g for b in g)
                            for g in product(range(3),repeat=3)}
                self.assertEqual(set(accepted),partitions)
                self.assertEqual(len(accepted),5)
                mask=np.zeros(333,bool)
                mask[keep]=True
                tables=four(read('severe_plans')[name]['seen'],mask)
                np.testing.assert_array_equal(tables,read('recovered'))
                self.assertEqual(digest(tables),rec[arm]['sha'])

    def test_six_questions(self):
        for rec in read('implications')['experiments'].values():
            lab=rec['labels']
            self.assertEqual(len(lab),64)
            # Exactly one true completion of the essential coordinates.
            self.assertEqual(sorted(lab.count(k) for k in set(lab)),[1,63])
            for arm,col in [('off',1),('on',2)]:
                paths=rec['policy']
                ends={}
                maximum=0
                for i,answer in enumerate(lab):
                    state=len(paths)-1
                    used=set()
                    while paths[state][0]:
                        j=paths[state][col]
                        self.assertIn(j,range(6))
                        self.assertNotIn(j,used)
                        used.add(j)
                        state-=(2-((i>>j)&1))*3**j
                    maximum=max(maximum,len(used))
                    self.assertEqual(ends.setdefault(state,answer),answer)
                self.assertEqual(maximum,6)
                w=rec[arm]['report']['selected']
                self.assertEqual(lab.count(w),1)
                self.assertEqual(len(rec[arm]['readings']),6)

    def test_unidentifiable_four_site_exception(self):
        # Exception forbids exactly the settings that link all four sites.
        full=read('recovered')
        small=[p for p in full if len(set(map(tuple,p)))!=1]
        self.assertEqual((len(full),len(small)),(94,92))
        for triple in combinations(range(4),3):
            a,b=({pack(proj(p,triple)) for p in source} for source in (full,small))
            self.assertEqual(len(a),22)
            self.assertEqual(a,b)

    def test_independent_fixed_batch(self):
        # A subset fails if all its observations can agree across two distinct groups.
        m=read('derived')['off']['model']
        n=len(m['actions'])
        bad=np.zeros(1<<n,bool)
        for p,q in combinations(m['worlds'],2):
            if p['group']!=q['group']:
                mask=sum((a==b)<<i for i,(a,b) in enumerate(zip(p['row'],q['row'])))
                bad[mask]=True
        for j in range(n):
            v=bad.reshape(-1,2,1<<j)
            v[:,0]|=v[:,1]
        counts=np.bincount([int(k).bit_count() for k in np.flatnonzero(~bad)],minlength=n+1)
        self.assertEqual(int(np.flatnonzero(counts)[0]),9)
        self.assertEqual(counts[9],272)
        np.testing.assert_array_equal(counts,m['proof'][1][2:])
