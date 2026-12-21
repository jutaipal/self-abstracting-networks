import unittest
import torch
from matrices import basis,fragments,ancestors,fit

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(455)
        self.x=torch.randn(60,10)
        self.y=torch.randn(60,3)
        self.x[:,4:]+=.92*self.x[:,:1]
    def check(self,a,b,atol=1e-10):
        torch.testing.assert_close(a,b,atol=atol,rtol=atol)
    def test_prefix(self):
        x,y=self.x,self.y
        b=basis(x,y)
        self.check(b.q.T@b.q,torch.eye(10))
        self.check(x@b.t,b.q)
        self.check(b.q.T@b.error,torch.zeros(10,3))
        for i in range(1,11):
            self.check(b.q[:,:i]@b.c[:i],x[:,:i]@torch.linalg.lstsq(x[:,:i],y).solution)
        z=torch.randn(11,10)
        self.check(b.predict(z,torch.ones(10)),z@torch.linalg.lstsq(x,y).solution)
        other=basis(x.flip(1),y)
        self.check(other.predict(z.flip(1),torch.ones(10)),b.predict(z,torch.ones(10)))
    def test_all_residuals(self):
        x,y=self.x,self.y
        b=basis(x,y)
        f=torch.randn(60,8)
        masks=ancestors(1,3)
        masks=torch.cat((masks,torch.zeros(2,8)))
        scores=b.queries(f,masks)
        e,d,c=b.deletion()
        self.check(x.T@d,torch.eye(10))
        for j in range(10):
            h=x[:,torch.arange(10)!=j]
            ref=y-h@torch.linalg.lstsq(h,y).solution
            self.check(e+d[:,j:j+1]*c[j],ref)
            if j<8:
                q=b.q[:,masks[:,j].bool()]
                self.check(scores[j],f[:,j]@(y-q@(q.T@y)))
    def test_lift(self):
        x,y=self.x,self.y
        x[:,1]=x[:,0]
        x[:,3]=0
        b=basis(x,y,lift=.01)
        self.check(b.q.T@b.q,torch.eye(10))
        self.check(b.t@b.c,torch.linalg.solve(x.T@x+.01*torch.eye(10),x.T@y))
        self.check(b.q[:len(x)].T@b.q[:len(x)],torch.eye(10)-.01*b.t.T@b.t)
    def test_merge(self):
        roots=self.x[:,:2]
        logits=torch.randn(60,14)
        bank,leaves=fragments(roots,logits,3)
        self.check(leaves.reshape(60,2,-1).sum(2),roots)
        b=basis(bank,self.y)
        g=torch.cat((torch.ones(2),torch.zeros(14)))
        self.check(b.predict(bank,g),roots@torch.linalg.lstsq(roots,self.y).solution)
        self.check(b.predict(bank,torch.ones(16)),leaves@torch.linalg.lstsq(leaves,self.y).solution)
        # Restoring the contrast requires no new fit.
        self.check(b.predict(bank,torch.ones(16))-b.predict(bank,g),b.q[:,2:]@b.c[2:])
    def test_gradient(self):
        a=torch.randn(21,2)
        z=torch.randn(21,3)
        w=torch.randn(3,6,requires_grad=True)
        y=torch.randn(21,2,requires_grad=True)
        test=torch.randn(7,2)
        v=torch.randn(7,3)
        def value(w,y):
            x,_=fragments(a,z@w,2)
            xx,_=fragments(test,v@w,2)
            weight,offset,b,g=fit(x,y,2)
            return xx@weight+offset
        self.assertTrue(torch.autograd.gradcheck(value,(w,y),atol=1e-6,rtol=1e-4))
        grad=torch.autograd.grad(value(w,y).square().mean(),w)[0]
        self.assertGreater(grad.norm().item(),1.e-8)
    def test_deep_query(self):
        a=ancestors(2,3)
        self.assertEqual(torch.where(a[:,15])[0].tolist(),[1,3,7])
        self.assertEqual(torch.where(a[:,8])[0].tolist(),[0,2,4])

class Pilot(unittest.TestCase):
    def test_replay(self):
        from pilot import evaluate,CASES,ARMS
        one,two=list(evaluate(9078)),list(evaluate(9078))
        self.assertEqual(len(one),2*len(CASES)*len(ARMS))
        for l,r in zip(one,two):
            l.pop("seconds")
            r.pop("seconds")
            self.assertEqual(l,r)
            if l["arm"]=="merged" and l["case"]!="null":
                self.assertAlmostEqual(l["net"],0)
    def test_dual(self):
        from matrices import conditional
        torch.manual_seed(8)
        x=torch.randn(96,9)
        x[:,4:]+=.9*x[:,:1]
        y=torch.randn(96,2)
        b=basis(x,y)
        order=torch.tensor([1,0,7,2,5,6,4,3,8])
        alt=basis(x[:,order],y)
        for joint in (False,True):
            c,g=conditional(x,y,b,2,joint)
            cc,gg=conditional(x[:,order],y,alt,2,joint)
            torch.testing.assert_close(b.q@c,alt.q@cc)
            torch.testing.assert_close(g[order[2:]-2],gg)
            if joint:
                d=torch.cat((torch.zeros(2),(1-g)/g/b.t[2:].square().sum(1)))
                reference=torch.linalg.solve(x.T@x+torch.diag(d),x.T@y)
                torch.testing.assert_close(b.t@c,reference)
        def predict(x):
            b=basis(x,y)
            c,g=conditional(x,y,b,2,True)
            return b.q@c
        self.assertTrue(torch.autograd.gradcheck(predict,(x.requires_grad_(),),fast_mode=True))
