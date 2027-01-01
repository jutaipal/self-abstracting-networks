"""Replay and independently audit the benchmark without access to the C++ solvers."""
from functools import lru_cache
from itertools import product
import unittest
import numpy as np
import data
from sharing.simulator import rules,banks
from branch.freeze import banks as previous
from branch.stress import stress_banks
from replicate import replication
from .plan import OUT
from .prepare import Replay,scarce
from .checkpoints import read
from .challenge import challenge
from .acquire import digest
from .transfer import fresh


class Audit(unittest.TestCase):
    def test_minimum(self):
        # All possible assignments in both policies, no evaluation outcomes.
        count=0
        for key,results in read('acquisition').items():
            with np.load(OUT/(key+'_plans.npz')) as saved:
                for name,r in results.items():
                    if r['status']!='ready':
                        continue
                    count+=1
                    labels=saved[name+'_labels']
                    tree=saved[name+'_paths']
                    k=r['fixed']
                    ids=np.arange(2**k)
                    w=r['bounds']['witness']
                    # Every variable necessary in a fixed batch. A single
                    # assignment forces the same queries even adaptively.
                    differences=[labels!=labels[ids^(1<<i)] for i in range(k)]
                    self.assertTrue(all(v.any() for v in differences))
                    self.assertEqual(sum(int(v[w]) for v in differences),r['worst'])
                    for arm in (1,2):
                        states=np.full_like(ids,3**k-1)
                        depth=np.zeros_like(ids)
                        for _ in range(k):
                            live=tree[states,0]>0
                            if not live.any():
                                break
                            j=tree[states[live],arm].astype(int)
                            self.assertTrue(((j>=0)&(j<k)).all())
                            power=3**j
                            self.assertTrue(((states[live]//power)%3==2).all())
                            states[live]-=(2-((ids[live]>>j)&1))*power
                            depth[live]+=1
                        self.assertTrue((tree[states,0]==0).all())
                        self.assertEqual(len(set(zip(states,labels))),len(set(states)))
                        self.assertEqual(depth.max(),r['worst'])
                    self.assertTrue(r['exact'])
        self.assertEqual(count,48)

    def test_independent_depth(self):
        with np.load(OUT/'scattered_plans.npz') as z:
            labels=z['scattered_85906_labels']
        @lru_cache(None)
        def depth(ordered):
            if len(set(ordered))==1:
                return 0
            q=np.asarray(ordered)
            return 1+min(max(depth(tuple(col.flatten())) for col in
                q.reshape(-1,2,1<<k).transpose(1,0,2)) for k in range(len(q).bit_length()-1))
        self.assertEqual(depth(tuple(labels)),read('scattered_plans')['scattered_85906']['worst'])
        p=read('scattered_plans')['scattered_85913']
        self.assertEqual((p['fixed'],p['worst']),(12,11))

    def test_masked_input(self):
        # Never let a hidden observation influence which pairs are completed.
        for j in range(3):
            x=np.array(read('severe_input')[f'severe_{j}']['visible'])
            sensor=Replay()
            sensor.raw.reshape(x.shape)[x<0]=10**8
            np.testing.assert_array_equal(scarce(sensor,j),x)
            self.assertEqual(len(sensor.logs),128)

    def test_counterexamples(self):
        cases=challenge()
        self.assertEqual(cases,read('challenge'))
        self.assertEqual(len(cases),6)
        for d in cases.values():
            self.assertEqual((d['original'][-1],d['alternative'][-1]),(94,118))

    def test_repair_budget(self):
        target=digest(read('recovered'))
        old=read('control_input')
        rescue=read('rescue')
        self.assertEqual(set(rescue),{k for k,v in read('control_plans').items() if v['status']!='ready'})
        self.assertEqual(len(rescue),41)
        for name,r in rescue.items():
            for arm in ('off','on'):
                self.assertEqual(r[arm]['sha'],target)
                logs=old[name]['log']+r['pairs']+r[arm]['measurements']
                self.assertEqual(len({(i,j) for i,j,*_ in logs}),len(logs))
                self.assertEqual(len(logs)-128,r[arm]['cost'])

    def test_ledger(self):
        study=read('derived')
        self.assertEqual(study['on']['model'],study['off']['model'])
        model=study['on']['model']
        self.assertEqual((model['label']['exact']['worst'],model['proof'][1][0]),(7,9))
        n=count=0
        for record in read('checkpoint')['records'].values():
            for w,t in zip(model['worlds'],record['trials'],strict=True):
                self.assertEqual(t['found'],w['group'])
                n+=1
                for j in t['resets']:
                    reset=record['resets'][j]
                    self.assertEqual(w['group'],model['worlds'][j]['group'])
                    self.assertEqual(reset['inferred'],model['worlds'][j]['bits'])
                    self.assertEqual(len(reset['observations']),len(set(w['group'])))
                    count+=1
        self.assertEqual((n,count),(752,6048))

    def test_runner_equivalence(self):
        self.assertEqual(read('four_paths'),read('checkpoint')['records'])

    def test_sources_and_function_identity(self):
        def signatures(seq):
            return {tuple(sorted((a*c,b*c))) for _,abc in seq for a,b,c in abc}
        old=set.union(*(signatures(b) for b in (data.banks(),replication(),previous('primary'),
                              previous('replica'),stress_banks(),banks())))
        new=signatures(fresh())
        self.assertEqual(len(new),32)
        self.assertFalse(old&new)
        grid=np.array([x for x in product(range(5),repeat=3) if sum(x)<=4])
        prior=set()
        with np.load(OUT/'four_raw.npz') as raw:
            for s,abc in fresh():
                def col(suffix):
                    return raw[f'{s}_{suffix}']
                pts=col('coordinates').reshape(-1,3)
                self.assertFalse(set(map(tuple,pts))&set(map(tuple,data.pools(s,0)[0])))
                self.assertTrue((np.abs(pts)<=5).all())
                excluded=np.union1d(col('old'),col('probes'))
                columns=col('columns')
                lookup=dict(zip(col('truth'),col('answers'),strict=True))
                terms=data.legal(rules(s),3)
                sig=data.oracle(abc,terms,grid)
                answers=data.oracle(abc,terms,pts)
                mapping=dict(zip(sorted(set(map(tuple,sig))),sorted(lookup),strict=True))
                for v,y in zip(sig,answers,strict=True):
                    np.testing.assert_array_equal(lookup[mapping[tuple(v)]],y)
                for bits in product((0,1),repeat=4):
                    allowed={mapping[tuple(v)] for t,v in zip(terms,sig,strict=True)
                             if bits[int(t[0][1:])] or any(type(x) is int for x in t[1:])}
                    sel=col(''.join(map(str,bits))+'_ids')
                    self.assertEqual(set(columns[sel]),allowed-set(excluded))
                targets={x for x,c in mapping.items() if c not in excluded}
                self.assertFalse(targets&prior)
                prior.update(targets)
        self.assertEqual(len(prior),2472)
