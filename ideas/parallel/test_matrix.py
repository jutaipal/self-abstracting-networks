import json
import tempfile
from pathlib import Path
import unittest
import zipfile
import numpy as np
import torch
import matrix_run as m
import product
import bands


class MatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_disjoint(self):
        for stage in m.SIZE:
            cfg=m.design(stage)
            splits,pool=m.latent(81,cfg.n)
            x=np.concatenate(splits)
            self.assertEqual(len(x),len(np.unique(x,axis=0)))
            for rule in m.CORE:
                for a in splits:
                    self.assertEqual(m.target(a,rule)[1].sum(),len(a)//16)
            self.assertGreaterEqual(2*pool.shape[1]-256,64)
        ids=[set(range(m.START[s],m.START[s]+m.SIZE[s])) for s in m.SIZE]
        self.assertEqual(sum(map(len,ids)),len(set.union(*ids)))

    def test_intervention(self):
        # Check against the latent target function, including the interaction sign.
        for name in (*m.CORE,*m.TRANSFER):
            cfg=m.design('smoke')
            _,(_,_,_,xa,xb,dy)=m.dataset(817,name,.45,cfg,'cpu')
            q=np.linalg.qr(m.rng(817,1).normal(size=(cfg.width,cfg.width)))[0]
            z0=np.sign((xa.numpy()@q.T)[:,:16])
            z1=np.sign((xb.numpy()@q.T)[:,:16])
            self.assertTrue(np.all((z1!=z0).sum(axis=1)==1))
            self.assertFalse(m.target(z0,name)[1].any())
            self.assertTrue(m.target(z1,name)[1].all())
            np.testing.assert_allclose(dy.numpy(),m.target(z1,name)[0]-m.target(z0,name)[0],atol=1.e-6)

    def test_exact_rotation_and_sgd(self):
        # Plain gradient descent without coordinate-dependent scaling is equivariant.
        cfg=m.design('smoke')
        (x,y,_,_),_=m.dataset(14,'nested',1.,cfg,'cpu')
        w,q=m.init(42,cfg,'cpu')
        x,y,q=x.double(),y.double(),torch.linalg.qr(q.double())[0]
        p=[torch.cat([t[:1],t[:1]]).double() for t in w]
        p[0][1]=q.T@p[0][1]
        p=[t.requires_grad_() for t in p]
        opt=torch.optim.SGD(p,lr=.001)
        for _ in range(3):
            opt.zero_grad()
            pred=m.forward(torch.stack([x,x@q]),p)
            torch.testing.assert_close(pred[0],pred[1],atol=1.e-10,rtol=1.e-9)
            (pred-y).square().mean().backward()
            opt.step()

    def test_no_query_leakage(self):
        cfg=m.design('smoke')
        data,(_,_,_,x0,x1,_)=m.dataset(202,'nested',1.,cfg,'cpu')
        first,_=m.fit(data,(x0,x1),cfg,202)
        second,_=m.fit(data,(x0,-15*x1),cfg,202)
        n=len(data[3])+len(x0)
        for k in first:
            torch.testing.assert_close(first[k][:n],second[k][:n])

    def test_rotation_geometry(self):
        cfg=m.design('smoke')
        (x,y,_,_),_=m.dataset(11,'mixed',1.,cfg,'cpu')
        _,rot=m.init(11,cfg,'cpu')
        maps,overlap=m.matrix_views(x,y,y,y,rot)
        self.assertAlmostEqual(overlap.item(),1.,places=4)
        w=torch.randn(len(m.ARMS),32,32)
        saved=w.clone()
        m.project(w,maps,False)
        for k in ['plain','peer','rotated','late','back']:
            i=m.ARMS.index(k)
            torch.testing.assert_close(w[i],saved[i])
        p=maps['agree']
        i=m.ARMS.index('agree')
        torch.testing.assert_close(p.T@w[i],p.T@saved[i],atol=1.e-5,rtol=1.e-5)
        before=saved[i]-p@(p.T@saved[i])
        after=w[i]-p@(p.T@w[i])
        torch.testing.assert_close(after,before/2,atol=1.e-5,rtol=1.e-5)

    def test_product_identity(self):
        x=m.bits(np.arange(256),8)
        f,rare=m.target(x,'interaction')
        gate=x[:,0]*x[:,1]
        np.testing.assert_allclose(x.T@f,0.)
        np.testing.assert_allclose(x.T@(f*f),0.)
        a=x.T@(f*gate)/len(x)
        np.testing.assert_allclose(a,[0,0,-.125,-.125,-.125,-.125,0,0])
        self.assertTrue(np.array_equal(f*gate,1.-2.*rare))
        clean=product.base(x,f,x)
        np.testing.assert_allclose(clean,gate)

    def test_bands(self):
        for k in (3,4,5):
            first,second = [bands.sample(352,k,v) for v in (False,True)]
            for a,b in zip(first[0][1::2],second[0][1::2]):
                np.testing.assert_array_equal(a,b)
            for a,b in zip(first[1][1:3],second[1][1:3]):
                np.testing.assert_array_equal(a,b)
            self.assertEqual(first[1][2].sum(),2048//(2**k))
            for _,score in (first,second):
                np.testing.assert_array_equal(abs(score[-1]),2.)
                self.assertEqual(len(score[-1]),512)
        # Validation choice must be insensitive to unseen query rows.
        x,y,v,yv = first[0]
        t,_,_,a,b,_ = first[1]
        p,choice = bands.predict(x,y,v,yv,(t,a,b))
        q,again = bands.predict(x,y,v,yv,(t,a,b*5.))
        self.assertEqual(choice,again)
        for name in p:
            np.testing.assert_allclose(p[name][:-len(b)],q[name][:-len(b)])

    def test_projection_implementations(self):
        # Two implementations, same full-size problem, same switch, same predictions.
        for shape in ('binary','jitter','continuous'):
            (x,y,v,yv),(t,yt,r,a,b,dy) = bands.sample(343,4,shape,2048)
            diag = {}
            o,choices = bands.predict(x,y,v,yv,(t,a,b),diag)
            z = np.concatenate((v,t,a,b))
            h = x-x.mean(0)
            q = z-x.mean(0)
            g = product.base(h,y,np.concatenate((h,q)))
            got,gaps = m.alternating(torch.tensor(h),torch.tensor(g[:len(h)]*y),torch.tensor(q),len(v))
            for j,name in enumerate(bands.BASIC[1:]+bands.BANK):
                np.testing.assert_allclose(got[:,j].numpy()*g[len(h):],o[name],atol=1.e-8)
            np.testing.assert_allclose(gaps.numpy(),list(diag.values()),atol=1.e-8)
            if choices['checked'] in bands.BANK:
                self.assertLess(diag['gap_'+choices['checked'].split('_')[1]],.10)
        diag = {}
        fit,score = bands.sample(555,5,'binary',4096)
        self.assertEqual(score[2].sum(),128)
        self.assertEqual(len(fit[3]),1024)
        t,_,_,a,b,_ = score
        out,chosen = bands.predict(*fit,(t,a,b),diag)
        self.assertTrue(all(np.isfinite(p).all() for p in out.values()))

    def test_stats(self):
        self.assertAlmostEqual(m.paired_p(np.ones(6)),2/64)
        self.assertEqual(m.paired_p(np.zeros(8)),1.)
        np.testing.assert_allclose(m.holm([.01,.04,.02,.9]),[.04,.08,.06,.9])
        records=[dict(seed=m.START['confirm'],rule=k,scale=s) for k,s in m.cells('confirm')]
        self.assertEqual(len(m.complete_panels(records[:-1],'confirm')),0)
        self.assertEqual(len(m.complete_panels(records,'confirm')),1)
        self.assertEqual(m.tables(records,'confirm'),{})
        with self.assertRaises(ValueError):
            m.complete_panels(records*2,'confirm')

    def test_smoke_and_resumption(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            meta=m.stamp('smoke','cpu',root)
            job=next(m.ordered('smoke'))
            record=m.trial(*job,m.design('smoke'),'cpu')
            record['seconds']=1.
            file=m.file_for(root/'smoke',job)
            m.atomic(file,json.dumps(record).encode())
            self.assertEqual(record,m.read_cell(file,job))
            self.assertEqual(len(record['scores']),49)
            m.package(root,{'smoke':(meta,[record]),'confirm':(meta,[])})
            with zipfile.ZipFile(root/'matrix_results.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertIn('smoke/scores.tsv',z.namelist())
                self.assertNotIn('confirm/scores.tsv',z.namelist())
            meta['script_sha256']='other'
            (root/'smoke'/'manifest.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                m.stamp('smoke','cpu',root)

    @unittest.skipUnless(torch.cuda.is_available(),'needs local CUDA')
    def test_cuda(self):
        trial=m.trial(20093,'nested',.45,m.design('smoke'),'cuda')
        self.assertLess(trial['diagnostics']['init_gap'],.001)


if __name__=='__main__':
    unittest.main()
