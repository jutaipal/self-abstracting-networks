import unittest
from san.hasa.urhasa import DiscoveryLimit, Inconsistent, Limits, Untranslated, UrHASA


class InterventionTest(unittest.TestCase):
    def setUp(self):
        self.left = {"a": {"up": (400, "a"), "i": (0, "i"), "e": (0, "e")}}
        self.right = {"a": {"z": (0, "e"), "x": (397, "a"), "y": (0, "i")}}

    def fit(self, **kwargs):
        return UrHASA.interventions(self.left, self.right, tolerances=(5, None),
                                    max_errors=0, **kwargs)

    def test_translates_in_both_directions_and_checks_composition(self):
        bridge = self.fit()
        self.assertEqual(bridge.errors, 0)
        self.assertEqual(bridge.translate(["up", "e"]), ("x", "z"))
        self.assertEqual(bridge.translate(["z", "x"], reverse=True), ("e", "up"))
        with self.assertRaises(ValueError):
            bridge.check(["up"], group="a", expected=(400, "a"), measure=lambda p: self.fail())
        for actual, passed in [((395, "i"), (True, True)), ((394, "i"), (False, True)),
                               ((400, "a"), (True, False)), ((None, "i"), (False, True))]:
            check = bridge.check(["up", "i"], group="b", expected=(400, "i"),
                                 measure=lambda p: actual)
            self.assertEqual(check.passed, passed)
            self.assertEqual(check.released, ("x", "y") if all(passed) else None)

    def test_incomplete_but_some_actions_forced(self):
        self.right["a"]["z"] = (0, None)
        bridge = self.fit()
        self.assertEqual(len(bridge.maps), 2)
        self.assertEqual(bridge.translate(["up"]), ("x",))
        for name in ("i", "e", "absent"):
            with self.assertRaises(Untranslated):
                bridge.check(["up", name], group="new", expected=(400, "e"),
                             measure=lambda p: self.fail())
        with self.assertRaises(Untranslated):
            bridge.translate(["y"], reverse=True)

    def test_budget_and_missing_data(self):
        with self.assertRaises(DiscoveryLimit):
            self.fit(limits=Limits(permutations=5))
        self.right["a"]["x"] = (390, "a")
        with self.assertRaises(Inconsistent):
            self.fit()
        self.right["a"]["x"] = (float("nan"), "a")
        with self.assertRaises(ValueError):
            self.fit()
        self.right["a"]["x"] = (None, None)
        with self.assertRaises(Inconsistent):
            self.fit()

    def test_near_ties_and_action_order(self):
        bridge = UrHASA.interventions(self.left, self.right, tolerances=(5, None),
                                     max_errors=2, slack=2)
        self.assertEqual(len(bridge.maps), 2)
        self.assertEqual(bridge.translate(["up"]), ("x",))
        with self.assertRaises(Untranslated):
            bridge.translate(["e", "up"])
