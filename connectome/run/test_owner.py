import unittest,itertools
import numpy as np
import local_extension as le
import extension_fast as ref
import owner_counts as new

class OwnershipTests(unittest.TestCase):
    def check(self,a,emb):
        orders=le.parent_orders(emb)
        for width in (1,2):
            expected=le.counts(le.enumerate_paths(a,emb,len(emb[0]),width=width))
            self.assertEqual(expected,ref.deep_counts(a,emb,orders,width))
            self.assertEqual(expected,new.deep_counts(a,emb,orders,width))
    def test_overlap(self):
        for seed in range(30):
            a=np.random.default_rng(seed).random((13,13))<.4
            for p in ((0,1,2,3),(1,2,3,4),(2,3,5,6)):
                a[np.ix_(p,p)]=True
            np.fill_diagonal(a,False)
            emb=[q for p in ((0,1,2,3),(1,2,3,4),(2,3,5,6)) for q in itertools.permutations(p)]
            self.check(a,emb)
    def test_partial_and_deep(self):
        for seed in range(20):
            a=np.random.default_rng(seed+100).random((14,14))<.4
            np.fill_diagonal(a,False)
            for k in (4,6,9,13):
                p=tuple(range(k))
                q=p[:-1]+(k,)
                emb=[p,q,(1,0)+p[2:]]
                # Incomplete orbit in second group.
                self.check(a,emb)
    def test_recursive(self):
        for seed in range(4):
            a=np.random.default_rng(seed+200).random((13,13))<.35
            a[:5,:5]=True
            np.fill_diagonal(a,False)
            seeds=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
            for child in le.enumerate_paths(a,seeds,4).values():
                self.check(a,child)

if __name__=='__main__':unittest.main()
