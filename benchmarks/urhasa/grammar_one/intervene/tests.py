"""Audits independent of the planner and tests for failure modes."""
from collections import Counter,deque
from itertools import combinations
import unittest
import numpy as np
from exceptions.fit_new import banks as old
from paired.freeze import banks as paired
from .freeze import banks,keys
from .discover import read,OUT
from .device import execute


class Intervention(unittest.TestCase):
    def test_banks_and_origins(self):
        self.assertEqual(len(keys(banks())),16)
        self.assertFalse(keys(banks()) & (keys(old()) | keys(paired())))
        search=read('search')['devices']
        for name,plans in read('plans').items():
            for y,p in plans.items():
                roots=search[name+'_'+str(p['fold'])]['roots']
                self.assertTrue(set(roots).isdisjoint(p['roots']))
                self.assertEqual(p['roots'][0],int(y))
                self.assertTrue(all((x^int(y)).bit_count()==2 for x in p['roots'][1:]))

    def test_shortest_programs(self):
        panels=read('interfaces')
        for seed,w in read('programs').items():
            p=panels[seed]
            d={p['home']:0}
            pending=deque(d)
            while pending:
                i=pending.popleft()
                for a in p['transitions']:
                    if a[i] not in d:
                        d[a[i]]=d[i]+1
                        pending.append(a[i])
            self.assertEqual(len(d),32)
            for i,word in enumerate(w['words']):
                self.assertEqual(len(word),d[i])
                self.assertEqual(execute(int(seed),word)[0],i)

    def test_clean_only_cannot_identify(self):
        with np.load(OUT/'effects.npz') as e:
            for s in read('interfaces'):
                for j in range(2):
                    rows=[e[f'{s}_{i}_{j}'] for i in range(3)]
                    for r in rows[1:]:
                        np.testing.assert_array_equal(rows[0][:,:,[0,3]],r[:,:,[0,3]])
                    self.assertEqual(len({r.tobytes() for r in rows}),3)

    def test_truth_table_transfer(self):
        # Check all 32 x 20 possibilities against independent target ledgers,
        # including columns never used by any policy.
        with np.load(OUT/'targets.npz') as t,np.load(OUT/'effects.npz') as e:
            x,y=t['points'].T
            for s in read('interfaces'):
                for i in range(3):
                    key=f'{s}_{i}'
                    expected=np.unpackbits(t['87102_'+key],axis=-1,count=20)
                    code=2*(x[:,None]>>np.arange(20)&1)+(y[:,None]>>np.arange(20)&1)
                    for j in range(2):
                        predicted=e[key+'_'+str(j)][:,np.arange(20),code].transpose(1,0,2)
                        np.testing.assert_array_equal(predicted,expected)

    def test_exhaustive_setup_and_read_bounds(self):
        plans=read('plans')
        with np.load(OUT/'targets.npz') as t:
            x,y=t['points'].T
            for name,records in plans.items():
                ledger=np.unpackbits(t['87103_'+name],axis=-1,count=20)
                for code,p in records.items():
                    k=len(p['roots'])-1
                    if k==0:
                        self.assertEqual(p['depth'],0)
                        continue
                    base=ledger[(x==int(code))&(y==int(code))]
                    diff=ledger[(x!=int(code))&(y==int(code))]!=base
                    # At most one alternative can be ruled out by any scalar.
                    self.assertLessEqual(diff.sum(0).max(),1)
                    if not diff.any():
                        self.assertIsNone(p['depth'])
                        continue
                    self.assertEqual(p['depth'],k)
                    available=diff.any(2)
                    self.assertTrue(available[:,p['batch']].any(1).all())
                    count=len(p['batch'])-1
                    if count:
                        batches=np.array(list(combinations(range(32),count)))
                        self.assertFalse(available[:,batches].any(2).all(0).any())

    def test_every_search_arm(self):
        for key,report in read('evaluation').items():
            for arm,r in report.items():
                a=r['stats']
                if arm=='search_single' or key.endswith('_2'):
                    self.assertEqual(a['abstain'],220)
                elif key.endswith('_3'):
                    self.assertEqual(a['missed'],144)
                else:
                    self.assertEqual((a['detected'],a['false_alarms'],a['abstain']),(144,0,0))
                    self.assertEqual(a['worst'],6)
                    self.assertEqual(sum(map(len,r['paths'])),384)

    def test_reference_minima(self):
        with np.load(OUT/'targets.npz') as t:
            counts=Counter(t['points'][:,1].tolist())
            for r in read('transfer').values():
                for y,plans in r['devices'].items():
                    k=counts[int(y)]-1
                    if not k:
                        self.assertTrue(all(p['adaptive']==0 for p in plans.values()))
                        continue
                    self.assertIsNone(plans['30'])
                    for key,a,b in [('20',2*k,2*k),('21',k+1,2*k),('31',k+2,2*k+2)]:
                        p=plans[key]
                        self.assertEqual((p['adaptive'],p['fixed']),(a,b))
                        self.assertEqual(p['witness'].bit_count(),b)

    def test_reference_replay_and_selective_failure(self):
        for r in read('recheck').values():
            for arm in ('off','on'):
                for key in ('both','both_ref','three_ref','shift'):
                    self.assertEqual(r[key][arm]['wrong'],0)
                self.assertEqual(r['three_ref'][arm]['abstain'],220)
                self.assertEqual(r['selective'][arm]['misses'],144)
        # Independent impossibility check for a legal-looking change that
        # persists. The matched external reference can be identical in both.
        with np.load(OUT/'targets.npz') as t:
            x,y=t['points'].T
            clean={v:i for i,v in enumerate(y) if x[i]==v}
            for s in read('interfaces'):
                packed=t['87104_'+s+'_2']
                np.testing.assert_array_equal(packed,packed[[clean[v] for v in y]])
