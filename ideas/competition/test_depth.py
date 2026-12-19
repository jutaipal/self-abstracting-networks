import unittest
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal

from deep import pair_stats
from obstruction import problem,layers,gradients,bridge,residual_access
from sign import initial,replace
from summary import load


class Tests(unittest.TestCase):
    def test_full_stationarity_and_block(self):
        x,y,p,q = problem()
        for depth in range(2,7):
            old = [p]*depth
            h = layers(x,old)
            r = y-h[-1]
            assert_allclose(gradients(x,y,old),0,atol=2e-14)
            self.assertAlmostEqual(residual_access(x,r),1.)
            self.assertAlmostEqual(residual_access(h[-1],r),0.)
            new = bridge(x,y,old)
            assert_allclose(layers(x,new)[-1],y,atol=1e-12)
            for mask in range(2**depth-1):
                partial = [new[j] if mask>>j&1 else p for j in range(depth)]
                assert_allclose(layers(x,partial)[-1],h[-1],atol=1e-12)

    def test_common_signal_and_gates(self):
        x,y,p,q = problem()
        for theta in (0.,.1,.5,.9):
            old = [p+theta*q]*4
            h = layers(x,old)
            assert_allclose(h[-1]@p,x@p,atol=1e-13)
            assert_allclose(h[-1]@q,theta**4*(x@q),atol=1e-13)
            for a in h:
                assert_array_equal(a>0,x>0)
            new = replace(x,y,old)
            assert_allclose(layers(x,new)[-1],y,atol=1e-12)
            for state in layers(x,new):
                assert_array_equal(state>0,x>0)

    def test_balanced_gradient(self):
        x,y,p,q = problem()
        for depth in (2,3,4,5):
            s = .5
            a = gradients(x,y,[p+s*q]*depth)
            coeff = np.sum((x@q)**2)/len(x)*(s**depth+.8)*s**(depth-1)
            assert_allclose(a,[coeff*q]*depth,atol=1e-13)

    def test_gate_equivalence_at_start(self):
        x,y,p,q = problem()
        for kind in ('perturbed','reversed'):
            for seed in range(9601,9633):
                for h in layers(x,initial(p,q,kind,seed)):
                    assert_array_equal(h>0,x>0)

    def test_cross_layer_chains(self):
        h = np.random.default_rng(7).normal(size=(256,32)).clip(0)
        stats,links = pair_stats([h]*4)
        self.assertEqual(len(links),6)
        for value in stats.values():
            self.assertAlmostEqual(value,1.)

    def test_outputs(self):
        for f,n in [('sign',1746),('reroute',720),('depth',400),('obstruction',5)]:
            rows = load(f+'.tsv')
            self.assertEqual(len(rows),n)
            self.assertEqual(len({tuple(r.get(k) for k in ('start','seed','scale','step','method','depth'))
                                  for r in rows}),n)


if __name__=='__main__':
    unittest.main()
