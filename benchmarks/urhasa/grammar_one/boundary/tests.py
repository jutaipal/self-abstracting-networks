"""Independent checks for the observation boundary and the fixed-panel design."""
from collections import Counter
from itertools import combinations,product
import unittest
import numpy as np
from .calibrate import banks,keys,recent,paired,old
from .identify import read,earlier,OUT,PREV,prior,boolean_program
from .instrument import decode,pack
from .design import coloring


class ObservationBoundary(unittest.TestCase):
    def test_new_arithmetic(self):
        fresh=keys(banks())
        self.assertEqual(len(fresh),19)
        self.assertFalse(fresh&(keys(recent())|keys(old())|keys(paired())))
        self.assertEqual(len(read('ordinary')),66)

    def test_old_closure_and_aliases(self):
        with np.load(PREV/'targets.npz') as t:
            x,y=t['points'].T
            for seed,cert in read('insufficiency').items():
                metadata=prior('interfaces')[seed]
                reachable={metadata['home']}
                while True:
                    more={table[q] for q in reachable for table in metadata['transitions']}
                    if more<=reachable:
                        break
                    reachable.update(more)
                self.assertEqual(len(reachable),32)
                self.assertEqual({r['inputs'] for r in cert.values()},{640})
                self.assertEqual(Counter(len(v['equivalent']) for v in cert.values()),
                                 {0:18,1:24,2:42,3:8,6:2})
                self.assertEqual({(a,int(b)) for b,z in cert.items() for j,a in z['equivalent']},
                                 set(zip(x[x!=y],y[x!=y])))
                lookup={z:i for i,z in enumerate(y) if x[i]==z}
                for m in range(3):
                    raw=t['87104_'+seed+'_'+str(m)]
                    same=np.all(raw==raw[[lookup[z] for z in y]],axis=(1,2))
                    np.testing.assert_array_equal(same,(x==y)|(m==2))

    def test_reducer_and_fresh_sensors(self):
        r=read('composition')
        written,op=boolean_program(r['values'])
        self.assertEqual(written['code'],r['code'])
        for a,b in product(range(2),repeat=2):
            self.assertEqual(op(a,b),int(a!=b))
        with np.load(OUT/'integers.npz') as t:
            for s,model in read('fits').items():
                if s=='88101':
                    continue
                cube=decode(model,t[s+'_raw'])
                np.testing.assert_array_equal(pack(cube),t['codes'])
                # No dependence on guessed hidden group names.
                for m in range(16):
                    value=cube[:,0].copy()
                    for j in range(4):
                        if m>>j&1:
                            value^=cube[:,0]^cube[:,1<<j]
                    np.testing.assert_array_equal(cube[:,m],value)

    def test_minimum_panel(self):
        with np.load(OUT/'integers.npz') as t:
            a,b=t['challenges'].T
            x=np.searchsorted(t['codes'],a[a!=b])
            y=np.searchsorted(t['codes'],b[a!=b])
            physical=decode(read('fits')['88102'],t['88102_raw'])
            records=read('panels')['records']
            self.assertEqual(len(records),11*15)
            for r in records:
                m=r['pulse']
                indices=[j for j in range(4) if r['read']>>j&1]
                left,right=physical[x,m][:,indices],physical[y,m][:,indices]
                seen=(left!=right).any(1)
                self.assertEqual(int(seen.sum()),r['vector'])
                self.assertEqual(int((left.sum(1)!=right.sum(1)).sum()),r['count'])
                if r['inputs']<3 or r['outputs']<3:
                    self.assertLess(r['count'],144)
            hit=[r for r in records if r['count']==144 and r['inputs']==r['outputs']==3]
            self.assertEqual(len(hit),12)
            self.assertTrue(any(r['pulse']==7 and r['read']==11 for r in hit))

    def test_onebit_counts_and_odd_cycle(self):
        self.assertIsNone(coloring([(1,2),(2,3),(3,1)]))
        r=[r for r in read('panels')['records'] if r['count_bit'] is not None]
        self.assertEqual(len(r),1)
        self.assertEqual((r[0]['pulse'],r[0]['read']),(15,15))
        self.assertEqual(len(read('live')['1']['single']['count_bit']),144)

    def test_disjoint_history_requirements(self):
        # Separating supports are a combinatorial result, independent of
        # any deployment of the serialized historical recorder.
        declared=read('history')
        d=declared['delta_masks']
        self.assertEqual(len(d),6)
        self.assertTrue(all(v.bit_count()==2 for v in d))
        self.assertTrue(all(a&b==0 for a,b in combinations(d,2)))
        self.assertEqual(len(declared['solutions']),64)
        for sol in declared['solutions']:
            self.assertEqual(len(sol),6)
            mask=sum(1<<i for i in sol)
            self.assertTrue(all((mask&z).bit_count()==1 for z in d))

    def test_unknown_persistence(self):
        for k,r in read('live').items():
            self.assertEqual(r['safe']['clean'],18)
            self.assertEqual(r['safe']['abstain'],220 if k=='4' else 76)
            self.assertEqual(r['safe']['detected'],0 if k=='4' else 144)
        result=read('robust_check')['score']
        for arm in ['off','on','fixed']:
            for k,r in result.items():
                limit,width,ports=map(int,k.split('_'))
                possible=width>limit and min(width,ports)>=3
                self.assertEqual(r[arm]['detected']==144,possible)
                if limit>=width:
                    self.assertEqual(r[arm]['detected'],0)

    def test_prior_and_width_shift(self):
        results=read('budget_check')
        for arm in ['off','on']:
            k='3_3_'+arm
            self.assertEqual(results['1'][k+'_adaptive']['hits'],144)
            self.assertEqual(results['2'][k+'_adaptive']['hits'],12)
            self.assertEqual(results['2'][k+'_fixed']['hits'],144)
            self.assertEqual(results['4'][k+'_fixed']['hits'],0)
        self.assertTrue(all(v['false']==0 for r in results.values() for v in r.values()))
        self.assertGreater(read('budget_plans')['prior']['mixer']['alpha_star'],0)
