import unittest
import numpy as np
from batch_design import greedy


class Design(unittest.TestCase):
    def test_matches_full_recomputation(self):
        g=np.random.default_rng(591)
        for n,d in [(16,5),(12,18)]:
            x=g.normal(size=(n,d))
            x[:,1]=x[:,2]+.001*g.normal(size=n)
            for policy in ("gain","variance"):
                base=np.eye(d)*.75
                order,trace=greedy(base,x,n,criterion=policy)
                self.assertEqual(len(set(order)),n)
                for i,j in enumerate(order):
                    K=x@np.linalg.inv(base)@x.T
                    v=np.diag(K)
                    gain=np.mean(K*K,axis=0)/(1.+v)
                    np.testing.assert_allclose(trace[i],[v[j],gain[j],np.mean(v)],atol=1e-10)
                    metric=(v if policy=="variance" else gain).copy()
                    metric[order[:i]]=-np.inf
                    self.assertEqual(j,metric.argmax())
                    base+=np.outer(x[j],x[j])

    def test_veto(self):
        with self.assertRaises(ValueError):
            greedy(np.eye(2),np.zeros((4,2)),5,criterion="variance")
