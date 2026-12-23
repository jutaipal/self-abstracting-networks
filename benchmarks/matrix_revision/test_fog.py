import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from fog_model import activate,fit,inhibition,THETA
from fog_cases import Setting,generate,evaluate,settings
from fog_run import one


class FogTests(unittest.TestCase):
    def setUp(self):
        self.p = Setting("test",n=120,families=4,satellites=3)
        self.s = 1801

    def test_derivatives(self):
        x,u,_ = generate(self.s,self.p)[0]
        h,d = activate(x,u,.2,1.)
        fd = (activate(x,u,.200001,1.)[0]-activate(x,u,.199999,1.)[0])/2e-6
        np.testing.assert_allclose(fd,d,atol=1e-8)

    def test_compensation(self):
        x,u,_ = generate(self.s,self.p)[0]
        h,d = activate(x[:,:5],u[:,:5],.1,1.)
        b = np.random.default_rng(77).normal(size=(5,3))
        gram,hd,dd = [a.T@z/len(x) for a,z in ((h,h),(h,d),(d,d))]
        coef = inhibition(gram,hd,dd,b)
        energy = np.sum(b*b,axis=1)
        j = np.concatenate([h[:,:,None]*b/np.sqrt(energy[:,None]+1e-10),
                            d[:,:,None]*b],axis=1).transpose(0,2,1).reshape(-1,10)
        for i in range(5):
            v = j[:,i]
            rivals = np.delete(j,[i,5+i],axis=1)
            z = rivals.T@v/len(x)
            q = (z @ np.linalg.solve(rivals.T@rivals/len(x)+.002*np.eye(8),z)+1e-10)/(v@v/len(x)+1e-10)
            g = gram[i]**2/(gram[i,i]*gram.diagonal()+1e-10)
            g[i] = 0
            rival = g@energy/(g.sum()+1e-10)
            s = (rival-energy[i])/(1+energy[i]+rival)
            ref = .00001+.5*(1+np.tanh(.5*(np.array([1.,s,q,s*q])@THETA)))
            self.assertAlmostEqual(coef[i],ref,places=9)

    def test_hidden_fit_and_no_test_leakage(self):
        data = generate(self.s,self.p)
        direct = list(evaluate(self.s,self.p))
        train,val,(x,u,y,mu),k,oracle,*etc = data
        # Test changes must change measured prediction but never fitted parameters.
        saved = []
        def spy(*args):
            result = fit(*args)
            saved.append(result[:-1])
            if args[0]!="oracle":
                self.assertIsNone(args[5])
            return result
        with patch("fog_cases.fit",side_effect=spy):
            list(evaluate(self.s,self.p))
            other = (train,val,(x+1,u-1,y+7,mu-2),k,oracle,*etc)
            with patch("fog_cases.generate",return_value=other):
                changed = list(evaluate(self.s,self.p))
        m = len(direct)
        self.assertNotEqual(direct[0]["excess"],changed[0]["excess"])
        for a,b in zip(saved[:m],saved[m:]):
            for left,right in zip(a,b):
                np.testing.assert_array_equal(left,right)
        for r in direct:
            if r["mode"].startswith("known"):
                self.assertAlmostEqual(r["hidden_skill"],0.)

    def test_paired_generation_and_null(self):
        train,val,test,k,oracle,live,xp,up,_ = generate(self.s,self.p)
        big=generate(self.s,Setting("big",n=240,families=4,satellites=3))
        np.testing.assert_array_equal(train[0],big[0][0][:len(train[0])])
        np.testing.assert_array_equal(test[0],big[2][0])
        self.assertFalse(np.array_equal(train[0],val[0][:len(train[0])]))
        self.assertEqual(live.sum(),4)
        self.assertTrue(live[:k-4].all())
        t=np.sqrt(1-self.p.rho**2)
        np.testing.assert_allclose(self.p.rho*xp+t*up,
                                  self.p.rho*test[0][:,4:]+t*test[1][:,4:],atol=1e-12)
        null=generate(self.s,Setting("null",null=True))
        self.assertTrue((null[-1]==0).all())

    def test_replay_and_resume(self):
        for a,b in zip(evaluate(self.s,self.p),evaluate(self.s,self.p)):
            a.pop("seconds")
            b.pop("seconds")
            self.assertEqual(a,b)
        with TemporaryDirectory() as d:
            self.assertTrue(one(Path(d),self.p,self.s,8))
            self.assertFalse(one(Path(d),self.p,self.s,8))
        self.assertEqual(len({p.case for p in settings(True)}),76)


if __name__=="__main__":
    unittest.main()
