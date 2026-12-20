import contextlib,io,itertools,tempfile,unittest
from types import SimpleNamespace
import numpy as np
import extension_fast as ref
import local_extension as le
import owner_search as own

class SearchTests(unittest.TestCase):
    def test_match(self):
        a=np.random.default_rng(432).random((12,12))<.4
        np.fill_diagonal(a,False)
        a[:5,:5]=~np.eye(5,dtype=bool)
        emb=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
        for path,expected in le.enumerate_paths(a,emb,4,kernel=ref.extend).items():
            self.assertEqual(own.match(a,emb,path),expected)

    def test_screen(self):
        a=np.random.default_rng(433).random((16,16))<.35
        a[:5,:5]=True
        np.fill_diagonal(a,False)
        emb=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
        # Include a non-clique parent, then compare every score and RNG state.
        children=le.enumerate_paths(a,emb,4,kernel=ref.extend)
        parents=[emb, max((e for p,e in children.items() if len(p)==2),key=len)]
        original=ref.deep_counts
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for i,e in enumerate(parents):
                args=SimpleNamespace(depth=8,draws=7,swaps=3,engine='c',workers=1,
                                     stratified=True,checkpoint=tmp+'/ref'+str(i))
                r1=np.random.default_rng(99)
                expected=[r for r,_ in le.test(a,e,r1,args)]
                args.checkpoint=tmp+'/own'+str(i)
                args.workers=2
                r2=np.random.default_rng(99)
                try:
                    got=own.test(a,e,r2,args)
                    self.assertEqual(expected,got)
                    self.assertEqual(r1.random(),r2.random())
                finally:
                    ref.deep_counts=original

if __name__=='__main__':unittest.main()
