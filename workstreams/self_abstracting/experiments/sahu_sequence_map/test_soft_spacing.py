"""Numerical checks. Run python -m unittest test_soft_spacing."""
import unittest
import soft_spacing as m
import numpy as np


class TestSoft(unittest.TestCase):
    def test_enumeration(self):
        # Unequal widths, adjacent sites, overlap, final base and both orders.
        start = np.zeros((1, 80, len(m.IDS)))
        end = np.zeros_like(start)
        sites = [(0,0,8,.7), (0,10,8,.2), (1,6,7,.5),
                 (1,18,7,.6), (0,72,8,.9), (1,65,7,.1)]
        for i,a,w,v in sites:
            start[0,a,i] = v
            if a+w < 80:
                end[0,a+w,i] = v
        totals, windows = m.soft_pairs(start,end)
        for k, (i,j) in enumerate(m.PAIRS):
            hits = [(b-a-w, u*v) for p,a,w,u in sites for q,b,_,v in sites
                    if sorted([p,q]) == [i,j] and b >= a+w]
            self.assertAlmostEqual(np.expm1(totals[0,k]), sum(t for g,t in hits))
            for l,(lo,hi) in enumerate(m.WINDOWS):
                self.assertAlmostEqual(np.expm1(windows[0,16*k+l]),sum(t for g,t in hits if lo<=g<=hi))

    def test_strands(self):
        x = np.random.default_rng(143).integers(0,4,(16,80),dtype=np.uint8)
        for a,b in zip(m.features(x), m.features(3-x[:,::-1])):
            np.testing.assert_allclose(a,b,atol=1e-12)

    def test_holm(self):
        np.testing.assert_allclose(m.holm(np.array([.04,.03,.001,.8])),[.09,.09,.004,.8])


if __name__ == '__main__':
    unittest.main()
