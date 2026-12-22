import unittest
from excess_score import saved_score,excess_numerator
from replay_autoseed import screen
from rare_graph_pilot import run

class Excess(unittest.TestCase):
    def test_reverse(self):
        # 150 vs 100 beats 10 vs 1, even though its fold change is smaller.
        obs={(1,):150,(3,):10,(7,):2}
        bg={(1,):100,(3,):1,(7,):0}
        s={p:excess_numerator(v,bg[p]*1999,1999) for p,v in obs.items()}
        self.assertEqual(screen((),s),({(1,)},{(3,):(1,)},set()))
    def test_integer(self):
        n=2**55
        self.assertEqual(excess_numerator(n+1,1999*n,1999),1999)
        self.assertEqual(saved_score(dict(excess_numerator=str(n+1),draws='1999'),1999),n+1)
        self.assertEqual(saved_score(dict(excess='10320.593296648323'),1999),20630866)
        with self.assertRaises(ArithmeticError):saved_score(dict(excess=str(n)),1999)
        with self.assertRaises(ValueError):saved_score(dict(excess_numerator='5',draws='19'),1999)
    def test_repeat(self):
        self.assertEqual(run(2),run(2))
