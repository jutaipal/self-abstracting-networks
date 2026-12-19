import unittest
import numpy as np

import deep
import circular as c
import release as r


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.x,self.y,_,_,_,_,_ = deep.challenge(9501,3)
        self.net = deep.start(9501,self.x.shape[1])
        self.maps = c.calibrate(self.x,self.net,9501)

    def test_gradient(self):
        rng = np.random.default_rng(8)
        for arm in ('ff','long','adjacent','tonic','rank1','signed'):
            fb = self.maps[arm]
            grad = c.gradients(self.x,self.y,self.net,fb)
            dirs = [rng.normal(size=g.shape)*.01 for g in grad]
            def value(t):
                params = [p+t*d for p,d in zip([p for pair in self.net for p in pair],dirs)]
                net = list(zip(params[::2],params[1::2]))
                return .5*np.mean((c.sweep(self.x,net,fb)[1]-self.y)**2)
            h = 1e-6
            approx = (value(h)-value(-h))/(2*h)
            self.assertAlmostEqual(approx,sum((a*b).sum() for a,b in zip(dirs,grad)),places=6)

    def test_gain_and_controls(self):
        h,p = deep.forward(self.x,self.net)
        z = self.x@self.net[0][0]+self.net[0][1]
        for key in ('adjacent','long','shuffle','signed','rank1'):
            src,f = self.maps[key]
            self.assertAlmostEqual(np.linalg.norm(h[src-1]@f)/np.linalg.norm(z),.15)
            np.testing.assert_allclose(c.sweep(self.x,self.net,(src,0*f))[1],p)
        self.assertEqual(np.linalg.matrix_rank(self.maps['rank1'][1]),1)

    def test_same_adam(self):
        _,ref = next(deep.train(self.x,self.y,self.net,(32,),.002))
        _,alt = list((t,deep.forward(self.x,n)[1]) for t,n in
                     c.train(self.x,self.y,self.net,'ff',self.maps['ff']) if t<=32)[-1]
        np.testing.assert_allclose(deep.forward(self.x,ref)[1],alt,atol=1e-12)

    def test_exact_versus_gated(self):
        for row in r.controlled():
            if row['state']=='projected':
                self.assertAlmostEqual(row['risk'],.0046875)
            if row['state']=='gated' and row['arm'] in ('return','local') and row['gain']==1:
                self.assertLess(row['risk'],1e-25)
                self.assertAlmostEqual(row['slope'],-.8)
            if row['arm']=='bridge':
                self.assertLess(row['risk'],1e-25)

    def test_unseen_context(self):
        rng = np.random.default_rng(9272)
        g = np.repeat([1.,2.],16)
        d = np.tile([.45,-.45]+[0.]*14,2)
        z = np.column_stack((g,d-1.2*g,-d-.7*g))
        f = r.release_map(np.maximum(z,0.),z)
        g = rng.uniform(1,5,99)
        d = rng.uniform(-.5,.5,99)
        z = np.column_stack((g,d-1.2*g,-d-.7*g))
        act = np.maximum(z+np.maximum(z,0.)@f,0.)
        np.testing.assert_allclose(act[:,1]-act[:,2],d,atol=1e-12)


    def test_gain_grid_matches_forward(self):
        import choose_feedback as cf
        x,y,xx,yy,vx,tx,eff = deep.challenge(9501,3)
        maps = c.calibrate(xx,self.net,9501)
        options = list(cf.candidates(xx,vx,tx,self.net,9501,'feedback'))
        self.assertEqual(len(options),45)
        for name,gain,t,v,p in options[1:]:
            src,f = maps[name]
            for arg,expect in ((vx,v),(tx,p)):
                pred = c.sweep(arg,self.net,(src,f*(gain/.15)),t)[1]
                np.testing.assert_allclose(pred,expect,atol=1e-12)

    def test_control_without_preinstalled_decoder(self):
        # Learn the exception coefficient from zero in the gate example.
        # Test on larger common signals excluded from calibration.
        g = np.repeat([1.,2.,3.,4.],16)
        d = .5*((np.arange(64)%16==0)-1/16)
        z = np.column_stack([g,d-g,-d-g])
        h = np.maximum(z,0.)
        f = r.release_map(h[:32],z[:32])
        for available in (False,True):
            a = np.maximum(z+h@f,0.) if available else h
            feature = a[:,1]-a[:,2]
            target = -.8*d
            coef = np.linalg.lstsq(feature[:32,None],target[:32],rcond=None)[0][0]
            self.assertAlmostEqual(coef,-.8 if available else 0.)
            if available:
                np.testing.assert_allclose(coef*feature[32:],target[32:],atol=1e-12)


if __name__=='__main__':
    unittest.main()
