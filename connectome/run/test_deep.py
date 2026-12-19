import unittest,itertools
import numpy as np
import local_extension as le
import extension_fast as c
from seed_census import census

class DeepTests(unittest.TestCase):
 def test_counts(self):
  for seed in range(12):
   a=np.random.default_rng(seed).random((12,12))<.4
   np.fill_diagonal(a,False)
   self.assertEqual(len(list(le.shared_input_seeds(a))),census(a)[602])
   for k in (4,6,9):
    p=tuple(range(k))
    q=p[:-1]+(k,)
    emb=[p,q,(1,0)+p[2:],(1,0)+q[2:]]
    for width in (1,2):
     ref=le.counts(le.enumerate_paths(a,emb,k,width=width))
     self.assertEqual(c.deep_counts(a,emb,le.parent_orders(emb),width),ref)

 def test_recursive(self):
  a=np.random.default_rng(34).random((14,14))<.35
  np.fill_diagonal(a,False)
  a[:4,:4]=~np.eye(4,dtype=bool)
  emb=list(itertools.permutations(range(4)))
  for child in le.enumerate_paths(a,emb,4).values():
   ref=le.counts(le.enumerate_paths(a,child,len(child[0])))
   self.assertEqual(c.deep_counts(a,child,le.parent_orders(child),2),ref)

if __name__=='__main__':unittest.main()
