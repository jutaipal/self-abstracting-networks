import unittest
import numpy as np
import sleep as sl


class Dynamics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(193)
        self.z = rng.normal(size=(40,8))
        self.u = np.ones(8)/np.sqrt(8.)
        self.pars = self.u,1.,2.

    def test_contraction(self):
        a = np.linspace(-2.,2.,len(self.z))
        b = -a
        for gain in (0.,.5,.9):
            for cap in (True,False):
                x,_ = sl.run_mode(self.z,self.pars,gain,1,cap,a)
                y,_ = sl.run_mode(self.z,self.pars,gain,1,cap,b)
                self.assertTrue(np.all(abs(x-y)<=gain*abs(a-b)+1e-12))

    def test_restore(self):
        a,_ = sl.run_mode(self.z,self.pars,.5,48,True)
        b,_ = sl.run_mode(self.z,self.pars,1.5,64,True,a)
        self.assertLessEqual(np.max(abs(b)),2.)
        after,_ = sl.run_mode(self.z,self.pars,.5,48,True,b)
        np.testing.assert_allclose(after,a,atol=1e-12)

    def test_supercritical(self):
        z = np.ones((1,len(self.u)))
        shift,_ = sl.run_mode(z,self.pars,1.1,64,False)
        exact = 1.1*(self.u.sum()-1)*(1.1**64-1)/.1
        np.testing.assert_allclose(shift,[exact])

    def test_replay_control(self):
        rows = sl.one((9951,1))
        self.assertEqual(len(rows),20)
        ref = [row['risk'] for row in rows if row['arm']=='unchanged']
        self.assertEqual(len(set(ref)),1)
        self.assertAlmostEqual(ref[0],next(r['risk'] for r in rows
                                         if r['gain']==.5 and r['arm']=='copy'))


if __name__=='__main__':
    unittest.main()
