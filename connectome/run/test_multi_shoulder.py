import unittest,tempfile
from pathlib import Path
from multi_shoulder import diagnose,replay
from multi_pilot import run
class TestMulti(unittest.TestCase):
    def test_blockers(self):
        p=(1,7)
        s={(1,1):300000,(1,3):90,p:30}
        got,=diagnose((),s,{p})
        self.assertEqual(got['blockers'],[(1,1),(1,3)])
        self.assertFalse(diagnose((),s,set()))
        s[7,7]=100
        self.assertFalse(diagnose((),s,{p}))
        del s[7,7]
        s[1,3]=30
        self.assertFalse(diagnose((),s,{p}))
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder='a'*24
            t=Path(tmp)/folder;t.mkdir()
            (t/'scores.tsv').write_text('path\tcount\texpected\texcess\tadjusted_p_positive\n(1,1)\t101\t1\t100\t0.001\n(1,3)\t61\t1\t60\t0.001\n(1,7)\t31\t1\t30\t0.001\n')
            d=dict(parameters=dict(draws=1999,alpha=.05,max_tests=10,motif=4095),
                   rows=[dict(parent=[],cache=folder)])
            row,=replay(d,Path(tmp))
            self.assertEqual(row['extra'][0]['path'],(1,7))
    def test_repeat(self):
        self.assertEqual(list(run(45,2,199)),list(run(45,2,199)))
