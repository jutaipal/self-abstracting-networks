"""Audit posteriors, experiment menus, independent lower bounds and numerical replays."""
from itertools import combinations
from collections import Counter
import unittest
import numpy as np
from exceptions.design import read as earlier
from exceptions.fit_new import banks as older
from exceptions.rules import fit
from incomplete.prepare import Replay
from .acquire import split
from .check import scope,execute
from .design import OUT,read,signature
from .freeze import banks


class Contrast(unittest.TestCase):
    def test_alias_exhaustion(self):
        codes=set(earlier('model')['tables'])
        cells=set()
        aliases=set()
        for x in codes:
            for a,b in combinations(range(20),2):
                y=x^(1<<a)^(1<<b)
                if y in codes:
                    aliases.add((y,x))
                    self.assertEqual((a//5,b//5),(b%5-1,a%5-1))
                    cells.add((a,b))
        self.assertEqual((len(aliases),len(cells)),(144,6))
        plans=read('stable')
        self.assertEqual({(p['y'],z) for p in plans for z,t in p['worlds'] if p['y']!=z},aliases)
        for p in plans:
            # Distinct two-element difference sets share no scalar.
            self.assertEqual(len(p['worlds'])-1,p['worst'])
            masks=[p['y']^x for x,t in p['worlds'] if x!=p['y']]
            self.assertTrue(all(not a&b for a,b in combinations(masks,2)))

    def test_paths(self):
        for name in ('stable','reset'):
            for p in read(name):
                for arm in ('off','on'):
                    for (z,t),d in zip(p['worlds'],p[arm]['depth'],strict=True):
                        result,trace=execute(p[arm]['tree'],lambda q:(t>>q)&1)
                        self.assertEqual(result,z!=p['y'])
                        self.assertEqual(d,len(set(trace)))
                        self.assertEqual(d,len(trace))
                        self.assertEqual(signature(z),signature(t))
                        for q in trace:
                            h,i,j=scope(q)
                            allowed=[v for v in range(4) if v!=h]
                            self.assertEqual(5*allowed[i]+(allowed[j-1]+1 if j else 0),q)

    def test_fixed_optima(self):
        # Check every smaller fixed set by the downward closure of the
        # agreement masks of oppositely labelled rows.
        for name in ('stable','reset'):
            for p in read(name):
                if not p['worst']:
                    continue
                y=p['y']
                first=np.array([t for z,t in p['worlds'] if z==y])
                other=np.array([t for z,t in p['worlds'] if z!=y])
                same=~(first[:,None]^other)
                n=len(p['cols'])
                indices=sum(((same>>q)&1)<<j for j,q in enumerate(p['cols']))
                bad=np.zeros(1<<n,bool)
                bad[indices]=True
                for j in range(n):
                    v=bad.reshape(-1,2,1<<j)
                    v[:,0]|=v[:,1]
                counts=np.bincount([int(v).bit_count() for v in np.flatnonzero(~bad)],minlength=n+1)
                self.assertEqual(counts.tolist(),p['proof'][1][2:])
                self.assertEqual(p['fixed'],p['worst'])

    def test_state_and_persistence(self):
        # A fresh independent state for every scalar makes every single-bit
        # answer equally likely in every grouping, for every query.
        codes=earlier('model')['tables']
        for g in set(map(signature,codes)):
            c=np.array([q for q in codes if signature(q)==g])
            self.assertTrue(((c[:,None]>>np.arange(20))&1).sum(0).tolist()==[len(c)//2]*20)
        for model in read('check').values():
            self.assertFalse(any(r['persistent_flag'] for r in model['rows']))
        all_rows=read('unrestricted')
        for key,plans in all_rows.items():
            pairs=0
            for p in plans:
                for y in p['observed']:
                    for t,z in enumerate(codes):
                        exact=(t==y) if key=='stable' else (signature(z)==signature(codes[y]))
                        pairs+=int(t!=y and exact)
                        for arm in ('off','on'):
                            verdict,trace=execute(p[arm]['tree'],lambda q:(z>>q)&1)
                            self.assertEqual(verdict,not exact)
                            self.assertLessEqual(len(trace),7)
            self.assertEqual(pairs,0 if key=='stable' else 662)

    def test_fresh_banks(self):
        def keys(source):
            return {tuple(sorted([a*c,b*c])) for s,x in source for a,b,c in x}
        new=keys(banks())
        self.assertEqual(len(new),16)
        self.assertFalse(new&keys(older()))
        with np.load(OUT/'integers.npz') as raw:
            for s,_ in banks():
                bits=raw[str(s)+'_bits']
                self.assertEqual(bits.shape,(94,4,3,4))
                codes=raw[str(s)+'_codes']
                for h in range(4):
                    sites=[j for j in range(4) if j!=h]
                    rows=((codes[:,None]>>np.arange(20))&1).reshape(-1,4,5)
                    np.testing.assert_array_equal(rows[:,sites][:,:,[0]+[j+1 for j in sites]],bits[:,h])


class Acquisition(unittest.TestCase):
    def test_learning_input(self):
        training,hidden=split()
        sensor=Replay()
        complete=np.array([[sensor.read(i,j) for j in range(12)] for i in range(22)])
        self.assertTrue(np.all(training[:,0,None]==training[:,[4,8]]))
        stored=read('choices')
        self.assertTrue(stored['mixer']['mixer']['prior_rejected'])
        for seed,r in stored['trials'].items():
            self.assertEqual(sorted(r['order']),sorted(hidden))
            self.assertEqual(r['arms']['on'],r['arms']['off'])
            for mode,trial in r['arms'].items():
                x=training.tolist()
                for k,row in enumerate(trial['readings']):
                    masked=[-1]*12
                    for i,j,z,v in row:
                        self.assertEqual(z,sensor.raw[i,j//4,j%4])
                        self.assertEqual(v,complete[i,j])
                        self.assertEqual(masked[j],-1)
                        if mode!='shuffled':
                            self.assertEqual(i,r['order'][k])
                        masked[j]=v
                    x.append(masked)
                if seed=='86901':
                    self.assertEqual(fit(np.array(x)).tolist(),stored['clauses'][trial['path'][-1]])

    def test_stop_and_guard(self):
        s=read('stop')
        self.assertEqual((s['population_mean'],s['worst']),('59/7',29))
        self.assertTrue(all(r['stop'] and r['error']==[0,0] for r in s['orders']['matched']))
        g=read('guard')
        for mode,k in [('mixed',1),('all',2)]:
            data=g['audits'][mode]
            self.assertEqual(min(len(t['subset']) for t in data['checks'] if t['false_accept']==0),k)
        for mode in ('matched','shuffled'):
            self.assertEqual([r['cost'] for r in g['cases'][mode+'_none_0']['traces']],
                             [r['cost'] for r in s['orders'][mode]])
            safe=g['cases'][mode+'_two_1']
            self.assertEqual(safe['stop'],safe['correct'])
        self.assertEqual(g['cases']['shuffled_two_1']['stop'],39)
