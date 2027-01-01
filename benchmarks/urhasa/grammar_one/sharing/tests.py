"""Independent checks on split integrity, response bounds and raw executions."""
import json
import unittest
from itertools import combinations,permutations,product
import numpy as np
import data
from branch.stress import stress_banks
from branch.freeze import banks as previous
from replicate import replication
from .learn import OUT
from .simulator import banks,rules
from .policy import canonical


def read(k):
    return json.loads((OUT/(k+'.json')).read_text())


class Audit(unittest.TestCase):
    def test_disjoint_sources(self):
        old=set()
        for seq in (data.banks(),replication(),previous('primary'),previous('replica'),stress_banks(),banks()):
            for s,abc in seq:
                for a,b,c in abc:
                    key=tuple(sorted((a*c,b*c)))
                    self.assertNotIn(key,old)
                    old.add(key)

    def test_transfer_answers(self):
        # Ground truth directly on a unisolvent grid and the eight scored points.
        grid=np.array([x for x in product(range(5),repeat=3) if sum(x)<=4])
        prior=set()
        for s,abc in banks():
            label='primary' if s<85700 else 'replica'
            with np.load(OUT/(label+'.npz')) as raw:
                def col(suffix):
                    return raw[f'{s}_{suffix}']
                pts=col('coordinates').reshape(-1,3)
                self.assertFalse(set(map(tuple,pts))&set(map(tuple,data.pools(s,0)[0])))
                self.assertTrue((np.abs(pts)<=5).all())
                old,probes=col('old'),col('probes')
                never=np.union1d(old,probes)
                columns=col('columns')
                lookup={int(t):y for t,y in zip(col('truth'),col('answers'),strict=True)}
                all_terms=data.legal(rules(s),3)
                sig=data.oracle(abc,all_terms,grid)
                values=data.oracle(abc,all_terms,pts)
                # The catalogue indices are in lexicographic order of the grid signatures.
                mapping=dict(zip(sorted(set(map(tuple,sig))),sorted(lookup),strict=True))
                for v,y in zip(sig,values,strict=True):
                    np.testing.assert_array_equal(lookup[mapping[tuple(v)]],y)
                for bits in product((0,1),repeat=4):
                    allowed={mapping[tuple(v)] for t,v in zip(all_terms,sig)
                             if bits[int(t[0][1:])] or any(type(x) is int for x in t[1:])}
                    sel=col(''.join(map(str,bits))+'_ids')
                    self.assertEqual(set(columns[sel]),allowed-set(never))
                targets={x for x,c in mapping.items() if c not in never}
                self.assertFalse(targets&prior)
                prior.update(targets)
        self.assertEqual(len(prior),5028)

    def test_batch_minimum(self):
        # Independently enumerate feasible fixed subsets by upward closure
        # of agreements. No use of the exhaustive solver's recursion.
        for m in read('policies').values():
            h=m['worlds']
            n=len(m['actions'])
            for key in ('label','id'):
                invalid=np.zeros(1<<n,bool)
                for a,b in combinations(h,2):
                    if a[key]!=b[key]:
                        equal=sum((x==y)<<j for j,(x,y) in enumerate(zip(a['row'],b['row'])))
                        invalid[equal]=True
                for j in range(n):
                    view=invalid.reshape(-1,2,1<<j)
                    view[:,0,:]|=view[:,1,:]
                counts=np.bincount([int(k).bit_count() for k in np.flatnonzero(~invalid)],minlength=n+1)
                np.testing.assert_array_equal(counts,m[key]['batches'])
                self.assertEqual(int(np.flatnonzero(counts)[0]),m[key]['fixed'])

    def test_profiles_without_switch_model(self):
        base=read('policies')['4']
        archived=read('archive')
        def rows(m):
            return {(tuple(z['group']),tuple(z['row'])) for z in m['worlds']}
        self.assertEqual(archived['learned']['actions'],base['actions'])
        self.assertEqual(rows(base),rows(archived['learned']))
        self.assertTrue(all(z['remaining'][-1]<94 for z in archived['ablations']))
        self.assertEqual(archived['counts'],[1048576,65536,216,94])
        results=read('archive_check')
        self.assertNotIn(85601,[s for s,_ in results['tests']])
        self.assertEqual(results['summary']['correct'],results['summary']['trials'])

    def test_every_passive_transcript_is_ambiguous(self):
        worlds=read('policies')['4']['worlds']
        for w in worlds:
            shared={v['label'] for v in worlds if v['bits']==w['bits']}
            self.assertGreaterEqual(len(shared),4)
        # The unrestricted all-identical table has one missing entry.
        # Either completion is legal and can change the partition.
        rows=[(0,)*5]*4
        for i,j in product(range(4),range(5)):
            other=rows.copy()
            other[i]=tuple(int(k==j) for k in range(5))
            self.assertNotEqual(canonical(rows),canonical(other))

    def test_history_cost_and_resets(self):
        study=read('policies')['4']
        seen=read('discovery')['records']
        for bank in seen.values():
            for i,trial in enumerate(bank['trials']):
                h=study['worlds'][i]
                self.assertEqual(h['group'],trial['found'])
                for goal in ('label','id'):
                    trace=trial[goal]
                    self.assertEqual(len(trace),len(set(q for q,z,b in trace)))
                    remaining=[v for v in study['worlds'] if all(v['row'][q]==b for q,z,b in trace)]
                    self.assertEqual({v[goal] for v in remaining},{h[goal]})
                for j in trial['resets']:
                    r=bank['resets'][j]
                    self.assertEqual(r['inferred'],study['worlds'][j]['bits'])
                    self.assertEqual(len(r['observations']),len(set(trial['found'])))

    def test_literal_uniform_accuracy(self):
        # On a full state, every response group scores one hit weighted
        # by the fraction of eligible functions among all linked candidates.
        for label in ('primary','replica'):
            row=read(label)[0]
            s=str(row['seed'])
            with np.load(OUT/(label+'.npz')) as f:
                ii=f[s+'_1111_ids']
                old=np.isin(f[s+'_columns'],f[s+'_old'])
                allowed=old.copy()
                allowed[ii]=True
                abc=np.array(row['abc'])
                terms=data.legal(rules(row['seed']),1)+data.legal(rules(row['seed']),2)
                pts=f[s+'_coordinates'][:,0]
                x=data.oracle(abc,terms,pts)
                grid=np.array([v for v in product(range(5),repeat=3) if sum(v)<=4])
                _,idx=np.unique(data.oracle(abc,terms,grid),axis=0,return_index=True)
                old_vals=x[idx]
                target=f[s+'_answers'][np.isin(f[s+'_truth'],f[s+'_columns'][ii]),::2]
                hit=[]
                for current,before in zip(target.T,old_vals.T):
                    all_y=np.concatenate((current,before))
                    _,c=np.unique(all_y,return_inverse=True)
                    hit.append(np.mean(1/np.bincount(c)[c[:len(current)]]))
                ref=row['states']['1111']['scores']['random']['setup']['off']['exact']
                self.assertAlmostEqual(float(np.mean(hit)),ref)
