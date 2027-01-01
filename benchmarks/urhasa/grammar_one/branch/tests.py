"""Independent arithmetic and identifiability checks, including mixed worlds."""
import json
from itertools import product
from collections import Counter
import unittest
import numpy as np
import data
from evaluate import tup
from replicate import replication
from .design import identify
from .transfer import gate
from .freeze import OUT,banks
from .stress import stress_banks
from .score import check


def load(name):
    return json.loads((OUT/(name+'.json')).read_text())


def groups():
    yield 'primary',list(banks('primary'))
    yield 'replica',list(banks('replica'))
    yield 'stress',list(stress_banks())


class Audit(unittest.TestCase):
    def test_freeze_and_new_operations(self):
        check()
        used = set()
        for batch in [list(data.banks()),list(replication())]+[items for g,items in groups()]:
            for seed,ops in batch:
                for a,b,c in ops:
                    op=tuple(sorted((a*c,b*c)))
                    self.assertNotIn(op,used)
                    used.add(op)

    def test_one_question_boundary(self):
        for permitted in range(-2,3):
            for blocked in product(range(-2,3),repeat=3):
                for y in set(blocked)|{permitted}:
                    possible = {'free' for _ in [0] if y==permitted}|{'joint' for _ in [0] if y in blocked}
                    label=identify(permitted,False,blocked,y)
                    self.assertEqual(label,next(iter(possible)) if len(possible)==1 else 'ambiguous')
        self.assertEqual(identify(1,False,[2],3),'unsupported')

    def test_two_sites_are_unidentifiable(self):
        for probe in (0,1):
            a=list(product((0,1),repeat=2))
            open_after_one = [w for w in a if w[probe]==1]
            self.assertEqual({all(w) for w in open_after_one},{True,False})
        shared,local = gate(['all']),gate(['p','q'])
        for g,n in [(shared,1),(local,2)]:
            question=g.plan(1).experiment
            for value in (0,1):
                post=g.observe(question,value)
                self.assertEqual(post.world_count,n)
                if n==2:
                    self.assertNotEqual(question.name,post.plan(1).experiment.name)

    def test_hidden_function_ceiling(self):
        for name in ('primary','replica'):
            for w in load(name+'_scores')['worlds']:
                d=w['strict']
                n,m=d['counts']
                ceiling=.5*(1+(n-m)/n)
                self.assertAlmostEqual(ceiling,d['ceiling'])
                for row in d['scores']:
                    for arm in row.values():
                        self.assertLessEqual(arm['regime'],ceiling+1.e-10)
                        self.assertLessEqual(arm['joint'],arm['regime']+1.e-10)

    def test_direct_sensor_and_predictions(self):
        # Use independent simulator trees, NumPy evaluation and a unisolvent grid.
        # No catalogue, learner weights or fitted coefficients in this replay.
        grid=np.array([x for x in product(range(5),repeat=3) if sum(x)<=4])
        for group,items in groups():
            guards=load(group+'_guard')['worlds']
            report=load(group+'_transfer')['worlds']
            with np.load(OUT/(group+'_transfer.npz')) as raw:
                for i,(s,abc) in enumerate(items):
                    for w,rules in enumerate(data.laws(s)):
                        j=2*i+w
                        query=guards[j]['request']
                        probe=tup(query['term'])
                        x=np.array([query['input']])
                        self.assertEqual(int(data.evaluate(abc,probe,x)[0]),query['free'])
                        self.assertEqual([0]+[int(data.evaluate(abc,c,x)[0]) for c in probe[1:]],query['blocked'])
                        self.assertNotIn(query['free'],query['blocked'])
                        code=f'{s}_{w}_'
                        held=raw[code+'points'].reshape(-1,3)
                        inputs=data.pools(s,w)
                        self.assertTrue(set(map(tuple,held)).isdisjoint(map(tuple,inputs[0])))
                        self.assertTrue((abs(data.past(s,w,abc)[0]).max(axis=1)>5).all())
                        old = data.legal(rules,1)+data.legal(rules,2)
                        never = set(map(tuple,data.oracle(abc,old+[probe],grid)))
                        long=data.legal(rules,3)
                        self.assertIn(probe,long)
                        for label in ('free','joint'):
                            trees=[t for t in long if label=='free' or any(isinstance(a,int) for a in t[1:])]
                            sig=data.oracle(abc,trees,grid)
                            cases={tuple(v):t for t,v in zip(trees,sig) if tuple(v) not in never}
                            expected=data.oracle(abc,[cases[k] for k in sorted(cases)],held)
                            got=raw[code+label+'_answers'].reshape(8,-1).T
                            np.testing.assert_array_equal(expected,got)
                            self.assertNotIn(query['function'],raw[code+label+'_ids'])
                            self.assertEqual(report[j]['choices'][label]['selected'],label)

    def test_literal_one_number(self):
        # Reconstruct a paired anonymous trial, including the exact Bayes rule.
        s,abc=next(banks('replica'))
        rec=load('replica_scores')['worlds'][0]['strict']
        x=data.pools(s,0)[1,rec['selected'][0]][None,:]
        trees=data.legal(data.laws(s)[0],3)
        self.assertEqual(len(trees),rec['counts'][0])
        nested=[t for t in trees if any(isinstance(a,int) for a in t[1:])]
        self.assertEqual(len(nested),rec['counts'][1])
        a,b=[Counter(data.oracle(abc,ts,x).ravel()) for ts in (trees,nested)]
        acc=.5*sum(max(a[y]/len(trees),b[y]/len(nested)) for y in a)
        joint=.5*sum(1/len(nested) if b[y] else 1/len(trees) for y in a)
        self.assertAlmostEqual(rec['scores'][0]['off']['regime'],acc)
        self.assertAlmostEqual(rec['scores'][0]['off']['joint'],joint)
