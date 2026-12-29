"""Second calculations, using analytic moments and the saved evaluation traces."""
from collections import Counter
from fractions import Fraction
import csv
import math
import numpy as np


def rows(name):
    with open(name+".csv",encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_codes():
    table=rows('landscape')
    assert len(table)==2493
    assert len(set((r['common'],r['mask'],r['amp']) for r in table)) == len(table)
    for row in table:
        c,mask,a = [int(row[k]) for k in ('common','mask','amp')]
        k=mask.bit_count()
        # Symmetric differences of supports have zero mean unless empty or 142.
        corr2=2 if mask==14 else int(mask==128)
        rare = 4+a*a-2*a*corr2
        expected_cat = (2-corr2) if a else 0
        peak = 2-a if mask==14 else 2+a
        bits = 3+3*(c>=0)+2*(k>0)
        assert [int(row[j]) for j in ('mse121','rare_mse','cat4','worst','bits','rankbits')] == [
            rare + (0 if c==0 else 120 if c==-1 else 240), rare, expected_cat, peak,
            bits+3*k, bits+(math.comb(8,k)-1).bit_length()]
    for r in rows('subsets'):
        idx=int(r['requirements'])
        ok=lambda z: all(not(idx>>j & 1) or int(z[k])<=v for j,(k,v) in
                         enumerate(zip(('mse121','rare_mse','cat4','worst'),(4,3,0,3))))
        eligible=[v for v in table if ok(v)]
        code='bits' if r['code_col']=='3' else 'rankbits'
        for key,excl in [('min',lambda z:False),('no_proxy',lambda z:int(z['mask'])>=128),
                         ('no_triple',lambda z:z['mask']=='14')]:
            assert float(r[key]) == min((int(z[code]) for z in eligible if not excl(z)),default=math.inf)
    for row in rows("budget"):
        h = dict(aligned=Fraction(1), absent=Fraction(4,56), misleading=Fraction(0))[row['cue']]
        assert Fraction(int(row['num']),int(row['den'])) == h+(1-h)*Fraction(8-int(row['fee']),52)
    print("Checked all codes analytically, including both price conventions and all constraint subsets.")


def check_runs():
    count=0
    for name, family in [('runs','results'),('follow','followup')]:
        for cue in ('aligned','absent','wrong'):
            raw=rows(name+"_"+cue)
            groups=Counter()
            for r in raw:
                n, seed, votes = [int(r[k]) for k in ('n','seed','agreements')]
                matched = r['truth']==r['nominee']
                accepted = votes>=22
                assert int(r['pass'])==accepted
                key = (r['n'], r['arm'])
                if r['null']=='1':
                    groups[key,'noise'] += accepted
                else:
                    expected=(4,0,2) if not accepted else (0,0,0) if matched else (8,2,4)
                    assert tuple(int(r[k]) for k in ('rare_mse','cat4','worst')) == expected
                    groups[key,'confirmed']+=matched and accepted
                    groups[key,'mse']+=expected[0]
                    groups[key,'wrong']+=accepted and not matched
                    groups[key,'probes']+=int(r.get('scores',0))
                count+=1
            for s in rows(family):
                if s['cue']!=cue:
                    continue
                key=(s['n'],s.get('arm',s.get('policy')))
                assert groups[key,'noise']==int(s.get('accepted_null',s.get('null_pass')))
                assert groups[key,'confirmed']==int(s.get('recovered',s.get('confirmed')))
                assert groups[key,'wrong']==int(s['wrong'])
                assert abs(groups[key,'mse']/256-float(s['rare_mse'])) < 1e-6
                assert abs(groups[key,'probes']/256-float(s.get('avg_probes',0))) < 1e-6
    assert count==36864
    print("Checked",count,"arm observations (paired across methods, not independent samples).")
    for method in ['hard','soft','fallback']:
        r={s['cue']:s for s in rows('followup') if s['n']=='12' and s['policy']==method}
        gain={cue:int(s['wins'])-int(s['losses']) for cue,s in r.items()}
        print(method,"break-even mixture of aligned vs wrong, before costs:",
              Fraction(-gain['wrong'],gain['aligned']-gain['wrong']))


def null_check():
    # Verify the confirmation gate on fresh independent nulls. Compare
    # label shuffling of the true signal, which retains some row matches.
    rng=np.random.default_rng(293001)
    hist=np.zeros((33,3),dtype=np.int64)
    for _ in range(16):
        y=rng.integers(2,size=(4096,32))
        pred=rng.integers(2,size=y.shape)
        signal=np.logical_xor(pred,rng.normal(size=y.shape)<-1)
        for j,labels in enumerate((y,rng.permuted(signal,axis=1),signal)):
            hist[:,j]+=np.bincount((labels==pred).sum(axis=1),minlength=33)
    with open('null_audit.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['votes','independent','permuted_true_feature','unshuffled_true_feature'])
        w.writerows((i,*h) for i,h in enumerate(hist))
    assert (hist.sum(axis=0)==65536).all()
    print("22/32 sign check, independent, permuted correct feature, unshuffled correct feature:",*hist[22:].sum(axis=0),"/ 65536")
    assert abs(hist[22:,0].sum()/65536-sum(math.comb(32,k) for k in range(22,33))/2**32)<0.003


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    check_codes()
    check_runs()
    null_check()
