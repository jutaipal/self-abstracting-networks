"""Small exact controls independent of the main reported accuracy."""
import csv
from itertools import combinations
import json
import math
import unittest
import numpy as np
from san.hasa.urhasa.experiment import Probe
from instrument import Search,code,cosine,controls,candidates,EPS,generate,intervals
from simulate import OUT,oracle
from read_model import decode
from evidence import recover
from meta_reader import partitions


class DesignTests(unittest.TestCase):
    def test_bruteforce(self):
        rng = np.random.default_rng(75480)
        labels = [0,0,1,1,2,2]
        compared = [(a,b) for a,b in combinations(range(6),2) if labels[a]!=labels[b]]
        lengths = set()
        for _ in range(100):
            x = rng.integers(-8,9,(8,6))/10
            rad = rng.choice([0,.05,.1,.3])
            ps = [Probe((),i,row-rad,row+rad) for i,row in enumerate(x)]
            r = Search.design(labels,ps,radius=EPS)
            def margin(selected):
                return min(max(abs(x[p,a]-x[p,b])-2*rad for p in selected) for a,b in compared)
            for k in (1,2):
                best = max(map(margin,combinations(range(len(ps)),k)))
                if best>2*EPS:
                    self.assertEqual(k,len(r.indices))
                    self.assertAlmostEqual(best,margin(r.indices))
                    self.assertAlmostEqual(best,r.gap)
                    break
            else:
                self.assertFalse(r.indices)
            lengths.add(len(r.indices))
        self.assertEqual(lengths,{0,1,2})

    def test_cell_intersection(self):
        # Marginals overlap but no nuisance row fits both answers.
        p = np.array([0.,1.,2.])
        self.assertEqual(Search.compatible([0,0,1],[Probe((),0,p,p)]*2,[0.,1.],radius=.01),())
        with self.assertRaises(ValueError):
            Search.compatible([0,0,1],[Probe((),0,p,p)],[math.nan],radius=EPS)

    def test_boundaries(self):
        lo,hi = cosine(np.array([-5.,3.,7.]),np.array([.1,4.,-10.]))
        self.assertTrue(np.all(lo<=-1.) and hi[0]>=1. and hi[-1]>=1.)
        with self.assertRaises(RuntimeError):
            Search.probes(0,{"up":lambda x:x+1},{0:lambda x:([x],[x])},depth=1,limit=1)
        with self.assertRaises(ValueError):
            Search.probes(0,{},{0:lambda x:([2],[1])},depth=0)

    def test_design_and_endpoints(self):
        frozen = json.loads((OUT/"design.json").read_text())
        for key,depth in (("depth2",2),("complete",3)):
            labels,qs = generate(depth=depth)
            plan = frozen[key]
            self.assertFalse(Search.design(labels,qs,radius=EPS,max_readings=1).indices)
            probes = [qs[i] for i in plan["indices"]]
            self.assertEqual([code(p) for p in probes],plan["codes"])
            gap = min(max(max(p.low[i]-p.high[j],p.low[j]-p.high[i]) for p in probes)
                      for i,j in combinations(range(len(labels)),2) if labels[i]!=labels[j])
            self.assertEqual(gap,plan["gap"])
            for p in probes:
                for i,label in enumerate(labels):
                    g0,g1 = intervals()[i%16]
                    readings = [oracle(candidates()[label],controls(p),g) for g in np.linspace(g0,g1,101)]
                    # Finite differencing error in the independent forward simulator.
                    self.assertLessEqual(p.low[i]-1e-8,min(readings))
                    self.assertGreaterEqual(p.high[i]+1e-8,max(readings))

    def test_symmetries(self):
        for law in candidates():
            self.assertAlmostEqual(oracle(law,(0.,0.,0.,4.,1.5),.84),math.cos(4/3))
            # Reversing the relative impulse imitates the opposite sign.
            for u in (-.2,.1):
                settings = (.3,u,.5,4.,1.5)
                self.assertEqual(oracle(law,settings,-.8,-1.),oracle((-law[0],law[1]),settings,-.8))
        self.assertAlmostEqual(oracle((1.,1),(.2,0.,1.,4.,1.5),.6),
                               oracle((.5,2),(.2,0.,1.,4.,1.5),1.2),delta=1.e-15)

    def test_transcript(self):
        bits = json.loads((OUT/"blind.json").read_text())
        self.assertEqual(set(map(recover,bits)),{(i,) for i in range(4)})
        for bad in (bits[0][:-1],bits[0]+"1"):
            with self.assertRaises(ValueError):
                recover(bad)

    def test_same_predictions_by_construction(self):
        self.assertEqual([sum(map(len,partitions(n).values())) for n in (8,9)],[4140,21147])
        self.assertEqual(len(partitions(9)[2]),255)
        by_world = {}
        with open(OUT/"checked.tsv") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                terms,masks,bridge = decode(row["packet"])
                key = row["world"],len(terms)
                self.assertEqual(by_world.setdefault(key,(terms,masks,bridge)),(terms,masks,bridge))
        self.assertEqual(len(by_world),8)


if __name__=="__main__":
    unittest.main()
