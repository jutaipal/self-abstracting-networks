import unittest

if __package__:
    from .plan import make_plan
else:
    from plan import make_plan


class TestLadders(unittest.TestCase):
    def test_three_decades(self):
        p = make_plan(1000, 1_000_000)
        self.assertEqual(p["rungs"], [1000, 3162, 10000, 31623, 100000, 316228, 1000000])
        self.assertEqual(p["training_runs_per_seed"], 7)
        self.assertAlmostEqual(p["training_work_vs_full"], 1.462013)

    def test_checkpoints_share_training(self):
        p = make_plan(100, 1000, "checkpoint")
        self.assertEqual(p["rungs"], [100, 178, 316, 562, 1000])
        self.assertEqual(p["training_runs_per_seed"], 1)
        self.assertEqual(p["training_work_vs_full"], 1)

    def test_anchor_and_short_interval(self):
        self.assertEqual(make_plan(50, 2400)["rungs"], [50, 76, 240, 759, 2400])
        self.assertEqual(make_plan(7, 7)["rungs"], [7])

    def test_bisect_and_recompute_work(self):
        p = make_plan(100, 1000, refine=[(100, 316), (316, 1000)])
        self.assertEqual(p["rungs"], [100, 178, 316, 562, 1000])
        self.assertAlmostEqual(p["training_work_vs_full"], 2.156)

    def test_rounding(self):
        for top in range(1, 150):
            p = make_plan(1, top, "checkpoint")
            self.assertEqual(p["rungs"], sorted(set(p["rungs"])))
            self.assertEqual((p["rungs"][0], p["rungs"][-1]), (1, top))

    def test_invalid(self):
        for args in [(0, 3), (4, 2), (1, 10, "other"),
                     (1, 2, "data", [(1, 2)]), (1, 100, "data", [(1, 100)])]:
            with self.assertRaises(ValueError):
                make_plan(*args)


if __name__ == "__main__":
    unittest.main()
