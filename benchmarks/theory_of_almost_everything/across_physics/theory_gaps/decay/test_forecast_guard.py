"""Regression and falsification checks. Run in verified/ after forecast_test.py."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from lab_data import channel_sums
from san.hasa.forecast import ForecastGatekeeper,forecast_evidence
from san.hasa.gates import Tier0Gatekeeper
from san.hasa.types import MissionSpec,PillarProposal
from san.hasa.source_detector import choose_crossing,rank,decide
from crossing_test import generate


class TestReader(unittest.TestCase):
    def test_invalid_selected_and_unselected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"tiny.csv"
            rows=["header"]
            for v in ["1","1/1/1980","2","NaN","-1","0.5"]:
                rows.append(",".join(["0"]*8+["2048"]+[v]*2048))
            path.write_text("\n".join(rows)+"\n")
            self.assertEqual(list(channel_sums(path,[0,2])),[2048,4096])
            for ix in ([1],[3],[4],[5],[6],[0,0],[2,0]):
                with self.assertRaises(ValueError):
                    channel_sums(path,ix)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.x=np.tile([-.5,.5],512)
        self.y=self.x+np.tile([-1.,-1.,1.,1.],256)

    def assess(self,cls=ForecastGatekeeper,metric="mse",scale=1.,self_bias=None):
        g=cls(MissionSpec("test","test",primary_metric=metric),self.y,y_screen=self.y)
        p=PillarProposal("test","2C_symmetry_loss",scale*self.x,scale*self.x,
                         n_candidates_searched=9,pred_self_mutation=self_bias)
        before=g.mission
        e=g.evaluate_and_gate(p,cycle_idx=0)
        self.assertIs(g.mission,before)
        self.assertEqual((g.round_counter,len(g.history),g.cumulative_candidates_tested),(1,1,9))
        return g,p,e

    def test_strict_policy_remains_available(self):
        for cls,metric in [(Tier0Gatekeeper,"mse"),(ForecastGatekeeper,"mae")]:
            self.assertFalse(self.assess(cls,metric)[2].accepted)

    def test_audited_once_and_no_double_counting(self):
        g,p,e=self.assess()
        self.assertTrue(e.accepted)
        self.assertIs(g.champion_proposal,p)
        self.assertTrue(e.overfit_report["forecast_evidence"]["passed"])
        self.assertIn("variant_effect_suppression",e.overfit_flags)
        self.assertFalse(g.evaluate_and_gate(p,cycle_idx=1).accepted)
        self.assertIs(g.champion_eval,e)
        self.assertEqual((g.round_counter,len(g.history)),(2,2))

    def test_no_escape_for_biased_or_shrunken_model(self):
        self.assertFalse(self.assess(scale=.30)[2].accepted)
        self.assertFalse(self.assess(self_bias=np.ones(1024))[2].accepted)

    def test_screen_inversion_temporal_collapse_and_missing_side(self):
        for ps,p in [(-self.x,self.x),(None,self.x),(self.x,np.maximum(0,self.x)),
                     (self.x,np.r_[self.x[:512],-self.x[512:]])]:
            self.assertFalse(forecast_evidence(self.y,p,self.y,self.y,ps,
                                               np.zeros_like(self.x),9.)["passed"])

    def test_replay(self):
        out=json.loads(Path("gate_replay.json").read_text())
        for k in ("original","published","raw"):
            self.assertEqual(len(out[k]),24)
            for r in out[k]:
                self.assertEqual(r["old"],r["baseline"])
                self.assertEqual(r["new"]!=r["baseline"],r["kind"] not in ("null",0))
                self.assertEqual(r["gain"]>0,r["kind"] not in ("null",0))


class TestDayControls(unittest.TestCase):
    def test_noise_is_centered_by_day(self):
        from lab_sync import calendar,controls,correlation
        t=np.arange(24*33)*3600
        ids,groups=calendar(t)
        seed=92600
        z=np.random.default_rng(seed).normal(size=(2,len(ids),24))
        x,y=z-z.mean(axis=-1,keepdims=True)
        self.assertTrue(np.allclose(x.mean(axis=-1),0))
        first=controls(t)[0]
        self.assertEqual(first["null"],correlation(x,y,groups,seed+100))
        self.assertEqual(first["positive"],correlation(x,y+.25*x,groups,seed+100))


class TestAttribution(unittest.TestCase):
    def test_pairing_rank(self):
        i=np.arange(6)
        self.assertEqual(rank(i,i,6),6)
        self.assertEqual(choose_crossing(6),1)
        self.assertEqual(rank(np.tile(i,2),np.r_[i,(i+1)%6],6),11)
        self.assertEqual(rank(np.tile(i,2),np.r_[i,(i+2)%6],6),10)

    def test_symmetry_and_zero_excitation(self):
        x=np.random.default_rng(760).normal(size=5500)
        data,static=generate(12551,"source",.55,x,1)
        self.assertEqual(decide(*static[:3],6)[0],"unidentified")
        self.assertEqual(decide(*data[:3],6)[0],"source")
        rev=[(d,s,v,y) for s,d,v,y in data[:3]]
        self.assertEqual(decide(*rev,6)[0],"detector")
        flat=[(s,d,np.zeros_like(v),y) for s,d,v,y in data[:3]]
        self.assertEqual(decide(*flat,6)[0],"unidentified")


if __name__=="__main__":
    unittest.main(verbosity=2)
