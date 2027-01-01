import unittest
import numpy as np
from san.hasa.urhasa import UrHASA, Limits, DiscoveryLimit


class PrimitiveTest(unittest.TestCase):
    def test_recurs_and_translates_without_names(self):
        x = np.array([[0.], [.05], [3.], [3.01], [11.], [11.06]])
        y = np.column_stack((x[:, 0]*-3, x[:, 0]**2))
        p = UrHASA.primitives(x, y)
        self.assertEqual(len(p.left), 3)
        self.assertEqual(p.assign([.04], [-.08, 0]), p.groups[0])
        self.assertIsNone(p.assign([.04], y[-1]))
        mismatched = UrHASA.primitives(x, y[[0, 2, 4, 1, 3, 5]])
        self.assertEqual(len(mismatched.left), 1)

    def test_bound_and_floor(self):
        x = np.arange(8.).reshape(4, 2)
        self.assertEqual(len(UrHASA.primitives(x, x, floor=1).left), 1)
        self.assertEqual(len(UrHASA.primitives(x[:2], x[:2]).left), 1)
        with self.assertRaises(DiscoveryLimit):
            UrHASA.primitives(x, x, limits=Limits(cells=15))
        for y in (x[:2], x*np.nan):
            with self.assertRaises(ValueError):
                UrHASA.primitives(x, y)
