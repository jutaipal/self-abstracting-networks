import itertools
import unittest
import numpy as np
import local_extension as le

class ExtensionTests(unittest.TestCase):
 def test_resolution(self):
  import subprocess,sys
  p=subprocess.run([sys.executable,le.__file__,"--draws","99"],capture_output=True,text=True)
  self.assertEqual(p.returncode,2)
  self.assertIn("minimum attainable p",p.stderr)

 def test_plateaus(self):
  self.assertEqual(le.local_peaks({(1,):2,(1,16):2},4),[(1,)])
  self.assertEqual(le.local_peaks({(1,):2,(3,):2,(3,16):3},4),[(3,16)])
  self.assertEqual(le.local_peaks({(1,):0},4),[])

 def test_reverse_toggle(self):
  for p,q in [((2,16),(1,514)),((1,514),(2,16))]:
   self.assertIn(q,le.neighbours(p,4))

 def test_symmetry(self):
  a=np.zeros((6,6),bool)
  a[:4,:4]=True
  np.fill_diagonal(a,False)
  a[0,4]=a[4,5]=True
  emb=list(itertools.permutations(range(4)))
  paths=le.enumerate_paths(a,emb,4)
  self.assertEqual(set(paths),{(1,),(1,16)})
  self.assertEqual(len(paths[1,16]),6)
  self.assertEqual(set(le.enumerate_paths(a,emb,4,width=1)),{(1,)})
  self.assertEqual(len(le.parent_orders(paths[1,16])),6)

 def test_all_orders(self):
  for x in range(1,256):
   for y in range(1,1024):
    q=le.exchange(x,y,4)
    self.assertEqual(le.exchange(*q,4),(x,y))
    k=le.canonical((x,y),4)
    self.assertTrue(all(k))
    if q[0]:self.assertEqual(le.canonical(q,4),k)

if __name__=='__main__':unittest.main()
