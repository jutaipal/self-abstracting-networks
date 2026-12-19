import unittest,itertools
from types import SimpleNamespace
import numpy as np
import extension_fast as c
import frozen_extension as py
import local_extension as le

class FastTests(unittest.TestCase):
 def test_kernels(self):
  for seed in range(40):
   rng=np.random.default_rng(seed)
   a=rng.random((14,14))<.35
   np.fill_diagonal(a,False)
   mask=rng.random(a.shape)<.05
   mask |= mask.T
   emb=[tuple(rng.choice(14,5,replace=False)) for _ in range(10)]
   self.assertEqual(c.extend(a,emb),py.extend(a,emb))
   b,n=c.shuffle(a,mask,np.random.default_rng(seed),500)
   d,m=py.frozen_shuffle(a,mask,np.random.default_rng(seed),500)
   self.assertEqual(m,n)
   np.testing.assert_array_equal(b,d)
   if seed<3:self.assertEqual(list(le.clique_seeds(a)),py.seeds(a,4095))

 def test_overlap(self):
  for seed in range(20):
   a=np.random.default_rng(seed).random((13,13))<.4
   ss=[(0,1,2,3),(1,2,3,4),(2,3,5,6)]
   for p in ss:a[np.ix_(p,p)]=True
   np.fill_diagonal(a,False)
   emb=[q for p in ss for q in itertools.permutations(p)]
   for width in (1,2):
    ref=le.counts(le.enumerate_paths(a,emb,4,width=width))
    self.assertEqual(c.clique_counts(a,ss,width),ref)

 def test_census(self):
  from seed_census import census,edges
  for seed in range(5):
   a=np.random.default_rng(seed).random((9,9))<.35
   np.fill_diagonal(a,False)
   expected=np.zeros(4096,int)
   for p in itertools.combinations(range(9),4):
    seen={p[0]}
    for _ in range(3):seen|={j for i in seen for j in p if a[i,j] or a[j,i]}
    if len(seen)<4:continue
    code=min(sum(int(a[q[i],q[j]])<<k for k,(i,j) in enumerate(edges)) for q in itertools.permutations(p))
    expected[code]+=1
   np.testing.assert_array_equal(census(a),expected)

 def test_parallel(self):
  a=np.random.default_rng(7).random((16,16))<.3
  a[:4,:4]=True
  np.fill_diagonal(a,False)
  emb=list(itertools.permutations(range(4)))
  def run(engine,workers):
   args=SimpleNamespace(depth=8,draws=9,swaps=4,engine=engine,workers=workers)
   rng=np.random.default_rng(9)
   return le.test(a,emb,rng,args),rng.random()
  ref=run('python',1)
  self.assertTrue(ref[0])
  self.assertEqual(ref,run('c',1))
  self.assertEqual(ref,run('c',3))

if __name__=='__main__':unittest.main()
