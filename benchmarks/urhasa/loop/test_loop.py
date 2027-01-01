import hashlib
import itertools
import json
import unittest
import numpy as np
import torch
from loop import Graph,compile_table,fit,feature
from terrain import splits,signal,truth,SEEDS
from evaluate import expand,terms,exact
from fit import load,OUT,TEST_ARMS
from transfer import memory,CAL,TEST
from followup import prepare
from one import run


class Tests(unittest.TestCase):
    def test_table_and_grad(self):
        graph = Graph(20)
        x = torch.tensor(list(itertools.product((-1.,1.),repeat=3)),dtype=torch.float64)
        z = torch.cat([x,torch.zeros((len(x),17),dtype=x.dtype)],dim=1)
        for n in (2,3):
            cases = list(itertools.product((-1,1),repeat=n))
            for s in (-1,1):
                rule = tuple(int(s*np.prod(a)) for a in cases)
                sign,ports,_,code = compile_table(n,rule)
                graph.install(0,ports,sign)
                self.assertTrue(code)
                torch.testing.assert_close(graph(z,True)[:,0],s*x[:,:n].prod(1))
        self.assertIsNone(compile_table(2,(-1,-1,-1,1)))
        graph(z,True)[0,0].backward()
        self.assertTrue((graph.proj.grad[0].norm(dim=1)>0).all())
        self.assertEqual(sum(p.numel() for p in graph.parameters()),277)

    def test_expansion(self):
        for arm in ('ordinary','oval','frozen_edits'):
            m,_ = load('masked',SEEDS[0],arm)
            x = splits(SEEDS[0],'masked')['warm'][0][:48]
            actual = np.column_stack([feature(x,c) for c in terms])@expand(m)
            np.testing.assert_allclose(m.compute(x),actual,atol=1.e-12)

    def test_independent_scores(self):
        scores = json.loads((OUT/'scores.json').read_text())
        for world,arms in TEST_ARMS.items():
            with np.load(OUT/(world+'_pred.npz')) as pred:
                for i,s in enumerate(SEEDS):
                    data = splits(s,world,True)
                    for a in arms:
                        net,history = load(world,s,a)
                        for panel in ('iid','shift'):
                            x,y = data[panel]
                            p = pred[f'{s}_{panel}_{a}']
                            np.testing.assert_array_equal(p,net.compute(x))
                            e = np.linalg.norm(signal(x,s,world)-p)/np.sqrt(len(x))
                            self.assertAlmostEqual(e,scores[world][a][i][panel]['rmse'])
                        if a=='oval':
                            for phase in history['history'][1:]:
                                r = phase['revision']
                                self.assertEqual(r['accepted'],bool(r['attempted']) and r['gain_bits']>r['price_bits'])
        self.assertEqual(exact([0]*8),1)
        self.assertEqual(exact([1]*8),2/256)

    def test_no_future_effect(self):
        data = splits(SEEDS[0],'masked')
        # Later proposal and confirmation labels cannot influence the first update.
        data['v1'] = (data['v1'][0],-data['v1'][1])
        _,changed = fit(data,'oval',SEEDS[0])
        _,old = load('masked',SEEDS[0],'oval')
        self.assertEqual(json.loads(json.dumps(changed[:2])),old['history'][:2])

    def test_one_label_and_leakage(self):
        outcomes = json.loads((OUT/'one.json').read_text())
        for s,r in zip(SEEDS,outcomes):
            self.assertEqual(run(s),r)
            votes,lib,_,data = prepare(s)
            self.assertEqual(set(memory(s)[0]),set(truth(s)[:2]))
            self.assertEqual(len(np.intersect1d(data['ids'][:CAL],data['ids'][CAL:])),0)
            chosen = r['chosen']
            self.assertEqual(chosen['identified'],TEST)
            i = np.arange(TEST)
            v = np.array(chosen['compatible'])
            self.assertTrue((v[i,chosen['roles']]==1).all())
            self.assertTrue((v.sum(1)==1).all())

    def test_replay_weights(self):
        from fit import run
        run('masked',SEEDS[0],True)


if __name__=='__main__':
    unittest.main()
