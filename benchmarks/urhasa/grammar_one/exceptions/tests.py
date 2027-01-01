"""Independent audits of evidence, minimum tests and exhaustive membership."""
import unittest
from itertools import combinations
import numpy as np
from incomplete.space import ARR,ORDER
from .rules import OUT,fit,extend
from .design import read,sample
from .score import original,count_pairs
from .screen import screen


class Evidence(unittest.TestCase):
    def test_masks(self):
        target=read('model')['tables']
        full=original()
        for q in read('locked')['experiments'].values():
            for mode in ('on','off','random'):
                x=np.array(q['visible'])
                for r in q[mode]['path']:
                    self.assertFalse(count_pairs(x))
                    self.assertEqual(fit(x).tolist(),r['clauses'])
                    for i,j,integer,v in r['reads']:
                        self.assertEqual(x[i,j],-1)
                        self.assertEqual(v,full[i,j])
                        x[i,j]=v
                self.assertEqual(int((x>=0).sum()),220)
                self.assertEqual(extend(tuple(fit(x)))[1].tolist(),target)
                self.assertTrue((x[x>=0]==full[x>=0]).all())

    def test_screen_blind(self):
        full=original()
        rows=read('screen')
        self.assertEqual(len(rows),300)
        for r in rows:
            v=np.array(r['visible'])
            self.assertEqual((v>=0).sum(),122)
            self.assertFalse(count_pairs(v))
            # Poison unseen cells, including the unknown self responses.
            poison=np.where(v>=0,full,1-full)
            x,ids,_=screen(r['seed'],r['receiver'],lambda i,j:poison[i,j])
            self.assertEqual(ids,r['selected'])
            np.testing.assert_array_equal(x,v)
            for arm in ('random','off','on'):
                z=x.copy()
                for i,j,b in r[arm]['readings']:
                    self.assertEqual(z[i,j],-1)
                    self.assertEqual(full[i,j],b)
                    z[i,j]=b
                self.assertEqual((z>=0).sum(),128)
                self.assertFalse(count_pairs(z))

    def test_independent_laws(self):
        # Only after fitting. Check all 4096 tables against the four
        # properties, using composition of Boolean relations for transitivity.
        t=ARR.reshape(-1,3,4)
        rel=t[:,:,1:]!=t[:,:,:1]
        eq=t[:,:,0,None]==t[:,None,:,0]
        ok=rel.diagonal(axis1=1,axis2=2).all(1)
        ok&=(rel==rel.transpose(0,2,1)).all((1,2))
        ok&=(~rel|eq).all((1,2))
        ok&=(~(rel@rel)|rel).all((1,2))
        self.assertEqual(np.flatnonzero(ok).tolist(),read('model')['triples'])
        basis=read('explanation')['basis']
        self.assertEqual(basis['counts'],[0,0,0,20])
        chosen=set(basis['chosen'])
        self.assertTrue(chosen<=set(read('model')['clauses']))
        # A freely changed self cell invalidates one learned property
        # without altering the recorded 220 observations.
        x=sample()
        self.assertEqual((x==-1).sum(),44)
        for i,j in zip(*np.nonzero(x==-1)):
            alt=original()[i].copy()
            alt[j]^=1
            self.assertFalse(ok[int(alt@(1<<np.arange(12)))])

    def test_omission(self):
        results=read('evaluation')['experiments']
        for d in results.values():
            self.assertEqual(sum(v['exact'] for v in d['ablations'].values()),4)
            self.assertEqual(d['ablations']['26']['missed'],64)
            self.assertFalse(d['null']['exact'])


class DirectExperiments(unittest.TestCase):
    def test_deletions(self):
        from sharing.blind import proj
        model=read('deletions')
        codes=np.array(read('model')['tables'])
        tables=((codes[:,None]>>np.arange(20))&1).reshape(-1,4,5)
        observed=[]
        n=len(model['cols'])
        for case in model['cases']:
            observed.extend(case['indices'])
            group=np.isin(np.arange(len(codes)),case['indices'])
            for order in combinations(range(4),3):
                a={proj(t,order) for t in tables}
                self.assertEqual(a,{proj(t,order) for t in tables[~group]})
            # Every pair of opposite labels contributes an agreement mask.
            x=tables.reshape(-1,20)[:,model['cols']]
            same=(x[group,None,:]==x[None,~group,:])@(1<<np.arange(n))
            bad=np.zeros(1<<n,bool)
            bad[same]=True
            for j in range(n):
                v=bad.reshape(-1,2,1<<j)
                v[:,0]|=v[:,1]
            counts=np.bincount([int(k).bit_count() for k in np.flatnonzero(~bad)],minlength=n+1)
            self.assertEqual(counts.tolist(),case['proof'][1][2:])
            for mode in ('on','off'):
                self.assertEqual(max(map(len,case[mode]['paths'])),case['worst'])
            self.assertLessEqual(case['off']['mean'],case['on']['mean']+1.e-10)
            self.assertLessEqual(case['on']['weighted'],case['off']['weighted']+1.e-10)
        self.assertEqual(sorted(observed),list(range(94)))

    def test_global_certificates(self):
        legal=np.array(read('model')['tables'])
        with np.load(OUT/'certificates.npz') as z:
            proof=z['shortest_mask']
            # Check all reported disagreements in groups by witness mask.
            ids=np.arange(len(proof))
            order=np.argsort(proof)
            split=np.flatnonzero(np.diff(proof[order]))+1
            for chunk in np.split(order,split):
                mask=int(proof[chunk[0]])
                if mask==0:
                    np.testing.assert_array_equal(np.sort(chunk),legal)
                else:
                    self.assertFalse(np.isin(chunk&mask,legal&mask).any())
            # Independently check each smaller subset, including every
            # possible singleton. Every proper prefix extends to a legal table.
            size=np.array([i.bit_count() for i in range(1024)])
            width=size[proof>>10]+size[proof&1023]
            for k in range(1,int(width.max())):
                test=ids[width>k]
                for subset in combinations(range(20),k):
                    mask=sum(1<<j for j in subset)
                    allowed=np.zeros(1<<20,bool)
                    allowed[legal&mask]=True
                    self.assertTrue(allowed[test&mask].all())
            # All single flips violate the fitted family. A clean
            # transcript cannot certify membership before the last reading.
            np.testing.assert_array_equal(z['1_codes'].reshape(-1,20),legal[:,None]^(1<<np.arange(20)))
            self.assertTrue((proof[z['1_codes']]>0).all())
            self.assertEqual((proof[z['2_codes']]==0).sum(),144)

    def test_fresh_numerical_systems(self):
        abc=set()
        frozen=read('frozen')
        with np.load(OUT/'numerical.npz') as z:
            for s,r in frozen.items():
                for a,b,c in r['coefficients']:
                    self.assertTrue(13<=max(abs(a),abs(b))<=16)
                    abc.add(tuple(sorted((a*c,b*c))))
                np.testing.assert_array_equal(z[s+'_decoded'],np.tile([0,1],(20,1)))
                raw=z[s+'_raw']
                v=z[s+'_response']
                self.assertTrue(((raw==v[:,0])|(raw==v[:,1])).all())
                codes=(raw==v[:,1])@(1<<np.arange(20))
                self.assertEqual(codes.tolist(),read('model')['tables'])
        self.assertEqual(len(abc),32)
