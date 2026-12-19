"""Local verification. Confirmation scores are never used as test fixtures."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import branch_run as b
import torch
import numpy as np


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.fit,cls.score=b.data(30301,'independent',.45,128,'cpu')

    def test_splits(self):
        for name in b.RULES:
            z=b.state_sets(30301,name)
            self.assertEqual(len(z),len(np.unique(z,axis=0)))
            on=z[-b.P:]
            off=z[-2*b.P:-b.P]
            np.testing.assert_array_equal(np.sum(on!=off,axis=1),1)
            y,r=b.truth(z,name)
            self.assertTrue(r[-b.P:].all() and not r[-2*b.P:-b.P].any())
            if name not in ('pure_noise','smooth'):
                self.assertTrue((y[-b.P:]!=y[-2*b.P:-b.P]).all())
        self.assertFalse(set(b.jobs('smoke'))&set(b.jobs('confirm')))
        self.assertEqual(len(set(b.jobs('confirm'))),1800)

    def test_pairs_and_shuffle(self):
        f,score,z=b.data(30301,'shuffle',.45,128,'cpu',True)
        torch.testing.assert_close(f[0],self.fit[0])
        torch.testing.assert_close(score,self.score)
        for i,offset in ((1,0),(2,b.N)):
            groups=z[offset:offset+len(f[i]),:2]
            for mask in np.unique(groups,axis=0):
                idx=(groups==mask).all(1)
                np.testing.assert_array_equal(np.sort(f[i][idx]),np.sort(self.fit[i][idx]))
            self.assertFalse(torch.equal(f[i],self.fit[i]))
        a,ta=b.data(30301,'independent',1.,128,'cpu')
        d,td=b.data(30301,'independent',1.,256,'cpu')
        torch.testing.assert_close(a[1:],d[1:])
        torch.testing.assert_close(ta,td)
        self.assertEqual(torch.linalg.matrix_rank(d[0][:b.N]).item(),256)
        for name in ('smooth','gaussian'):
            _,_,z=b.data(30301,name,1.,128,'cpu',True)
            np.testing.assert_array_equal(abs(z[-b.P:]),abs(z[-2*b.P:-b.P]))

    def test_readout(self):
        model=b.Search(*self.fit)
        codes=torch.arange(len(model.h))[:,None]%torch.tensor([4,13,51])
        codes[-1,0]=80
        actual=model.levels(codes,model.y.mean()).numpy()
        for j in range(3):
            a=codes[:,j].numpy()
            count=np.bincount(a[:b.N],minlength=81)
            sums=np.bincount(a[:b.N],weights=model.y.numpy(),minlength=81)
            expect=np.where(count>0,sums/np.maximum(count,1),model.y.mean().item())
            np.testing.assert_allclose(actual[:,j],expect[a],atol=2e-6)

    def test_repeat_and_holdout(self):
        x,y,v=self.fit
        p,t=b.predict(x,y,v)
        q,u=b.predict(x,y,v)
        self.assertTrue(torch.equal(p,q) and torch.equal(t,u))
        z=x.clone()
        z[b.N+b.V:]=-7*z[b.N+b.V:]
        q,u=b.predict(z,y,v)
        torch.testing.assert_close(p[:,:b.N+b.V],q[:,:b.N+b.V])
        self.assertTrue(torch.equal(t,u))
        self.assertFalse(torch.equal(p[1:,b.N+b.V:],q[1:,b.N+b.V:]))
        alt=b.evaluate(self.fit,(-self.score[0],~self.score[1]))
        for i,name in enumerate(b.METHODS):
            self.assertEqual(alt[name]['candidate_index'],t[i,-1].item())
        err=(p[:,b.N:b.N+b.V]-v).square().mean(1)
        self.assertTrue((err[2:]<=err[1]+1.e-6).all())

    def test_reversal(self):
        class Recorder(b.Search):
            def propose(self,base,mean,parallel,last):
                extra,pred=super().propose(base,mean,parallel,last)
                if last:
                    self.saved=base
                else:
                    self.child=extra
                    self.first=base
                    self.rank=self.loss(pred).reshape(4,7).argmin(1)
                return extra,pred
        m=Recorder(*self.fit)
        m.roots()
        m.decide('branching')
        self.assertTrue(torch.equal(m.first,m.saved))
        m.decide('reversible')
        self.assertTrue(torch.equal(m.saved,m.child[:,7*torch.arange(4)+m.rank]))
        self.assertFalse(torch.equal(m.first,m.saved))

    def test_statistics(self):
        np.testing.assert_allclose(b.holm([.01,.04,.02,.9]),[.04,.08,.06,.9])
        self.assertEqual(b.paired_p(np.zeros(100)),1.)
        fake=[]
        for seed,rule,scale,width in b.jobs('confirm'):
            scores={name:dict.fromkeys(b.METRICS,1.) for name in b.METHODS}
            if width==256:
                scores['branching']['mse']=4.
            elif rule in b.RULES[:2] and scale==1.:
                scores['branching']['mse']=.5
                scores['branching']['rare']=1.5
                scores['recursive']['mse']=.8
            fake.append(dict(seed=seed,rule=rule,scale=scale,width=width,results=scores))
        self.assertFalse(b.reports(fake[:-1],'confirm'))
        tables=b.reports(fake,'confirm')
        parse=lambda k:list(csv.DictReader(io.StringIO(tables[k+'.tsv']),delimiter='\t'))
        self.assertEqual(len(parse('scores')),10800)
        rows=parse('primary')
        self.assertEqual(float(rows[0]['high_mse_reduction']),.5)
        self.assertEqual(rows[0]['passes'],'False')
        self.assertEqual(rows[3]['passes'],'True')
        self.assertEqual(float(parse('dimensions')[4]['mse']),3.5)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            folder=root/'confirm'
            meta,records,todo=b.load(folder,'confirm','cpu',False)
            job=todo[0]
            r=dict(seed=job[0],rule=job[1],scale=job[2],width=job[3],
                   results={arm:dict.fromkeys(b.METRICS,0.) for arm in b.METHODS})
            b.atomic(b.path_for(folder,job),json.dumps(r))
            _,saved,left=b.load(folder,'confirm','cpu',False)
            self.assertEqual(saved,[r])
            self.assertEqual(left,todo[1:])
            b.package(root,{'confirm':(meta,saved)})
            with ZipFile(root/'branch_results.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertNotIn('confirm/scores.tsv',z.namelist())
            meta['sha256']='changed'
            (folder/'manifest.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                b.load(folder,'confirm','cpu',False)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA device required')
    def test_gpu(self):
        d=b.data(30301,'independent',1.,256,'cuda')
        self.assertEqual(b.evaluate(*d),b.evaluate(*d))


if __name__=='__main__':
    unittest.main()
