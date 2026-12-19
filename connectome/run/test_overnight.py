import unittest,tempfile,contextlib,io
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import local_extension as le
from overnight_counts import shoulders

class Overnight(unittest.TestCase):
 def test_shoulder(self):
  scores={(7,):35,(15,):5,(127,):5}
  peaks=set(le.local_peaks(scores,4))
  self.assertEqual(peaks,{(7,),(127,)})
  self.assertEqual(shoulders(scores,peaks,4,None),{(15,):(7,)})
  scores[(11,)]=5
  self.assertNotIn((15,),shoulders(scores,peaks,4,None))
 def test_restart(self):
  a=np.random.default_rng(4).random((15,15))<.25
  np.fill_diagonal(a,False)
  emb=list(le.shared_input_seeds(a))
  self.assertTrue(emb)
  with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
   args=SimpleNamespace(depth=6,draws=35,workers=2,engine='c',checkpoint=folder,stratified=True,swaps=3)
   def run():
    rng=np.random.default_rng(100)
    rows=le.test(a,emb,rng,args)
    return rows,rng.random()
   initial=run()
   self.assertTrue(initial[0])
   next(Path(folder).glob('*/32.npz')).unlink()
   args.workers=1
   self.assertEqual(initial,run())
   self.assertEqual(initial,run())
if __name__=='__main__':unittest.main()
