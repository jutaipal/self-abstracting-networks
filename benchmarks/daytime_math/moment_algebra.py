#!/usr/bin/env python3
"""CPT008: exact factorized score, no n-by-number-of-swaps response matrix."""
from residual_repair import *
import math

def weighted_diff_power(Xminus,Xplus,w,k):
    """Weighted sum of (incoming - outgoing)^k for every pair.
    Output indexed [outgoing, incoming]. No N x (#swaps) array.
    """
    moment=np.zeros((Xminus.shape[1],Xplus.shape[1]))
    for l in range(k+1):
        r=k-l;coef=math.comb(k,l)*(-1)**r
        if r==0:
            moment+=coef*(w@(Xplus**l))[None,:]
        elif l==0:
            moment+=coef*(w@(Xminus**r))[:,None]
        else:
            moment+=coef*(Xminus**r).T@(w[:,None]*(Xplus**l))
    return moment

def factorized_gain(z,x,r,b,Q,j,B):
    minus=np.flatnonzero(B[:,j]);plus=np.flatnonzero(B[:,j]==0)
    A=x[:,minus];C=x[:,plus]
    g=b[j]+2*z@Q[:,j];q=Q[j,j]
    score=2*weighted_diff_power(A,C,r*g,1)
    score+=weighted_diff_power(A,C,2*q*r-g*g,2)
    if q!=0.:
        score+=weighted_diff_power(A,C,-2*q*g,3)
        score+=weighted_diff_power(A,C,np.full(len(x),-q*q),4)
    return score.ravel()

def benchmark(first=72100):
    rows=[]
    for typ in ('centered_binary','real'):
        for d in (64,256,1024):
            for n in (128,512):
                k=3;m=min(16,d//4)
                for j in range(3):
                    rng=np.random.default_rng(np.random.SeedSequence([first,d,n,j,int(typ=='real')]))
                    if typ=='real':x=rng.normal(size=(n,d))
                    else:
                        p=rng.uniform(.02,.7,d);x=(rng.random((n,d))<p)-p
                    B=np.zeros((d,k))
                    for t in range(k):B[rng.choice(d,m,replace=False),t]=1
                    z=x@B;c=rng.normal(size=quad(z).shape[1]);b,Q=linear_quadratic(c,k)
                    y=rng.normal(size=n);r=y-quad(z)@c
                    direct,moment=[],[];a=None;h=None
                    # Repeat timing; alternating order to reduce warm-cache bias.
                    for rep in range(3):
                        for method in (('direct','moment') if rep%2==0 else ('moment','direct')):
                            t=time.perf_counter()
                            if method=='direct':
                                _,_,a,_=moments(z,x,r,b,Q,j,B,'finite_gain');direct.append(time.perf_counter()-t)
                            else:
                                h=factorized_gain(z,x,r,b,Q,j,B);moment.append(time.perf_counter()-t)
                    diff=float(np.max(np.abs(a-h)));rel=diff/max(np.max(np.abs(a)),1e-12)
                    assert np.allclose(a,h,rtol=1e-8,atol=2e-7),(typ,d,n,j,diff,rel)
                    cands=m*(d-m)
                    rows.append(dict(kind=typ,d=d,n=n,group_size=m,trial=j,swaps=cands,max_abs_error=diff,max_rel_error=rel,
                        argmax_equal=int(np.argmax(a)==np.argmax(h)),direct_ms=1000*np.median(direct),moment_ms=1000*np.median(moment),
                        candidate_response_elements=n*cands,pair_score_elements=cands,reference_feature_elements=n*d,
                        direct_min_extra_bytes=8*n*cands,moment_one_pair_array_bytes=8*cands))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('moment_results'));p.add_argument('--first',type=int,default=72100);a=p.parse_args()
    check_algebra();rows=benchmark(a.first);write_rows(a.out/'runs.tsv',rows)
    g=defaultdict(list)
    for r in rows:g[r['kind'],r['d'],r['n']].append(r)
    out=[]
    for (t,d,n),rr in sorted(g.items()):
        r=dict(kind=t,d=d,n=n,replicates=len(rr))
        for key in ('swaps','max_abs_error','max_rel_error','argmax_equal','direct_ms','moment_ms','candidate_response_elements','pair_score_elements','reference_feature_elements','direct_min_extra_bytes','moment_one_pair_array_bytes'):
            r[key]=float(np.mean([x[key] for x in rr]))
        r['median_time_ratio']=float(np.median([x['direct_ms']/x['moment_ms'] for x in rr]));out.append(r)
    write_rows(a.out/'means.tsv',out)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,feature_types=['centered_binary','real'],sizes=[64,256,1024],observations=[128,512],repeats=3,math_precision='float64',timing='CPU wall clock; one BLAS thread; median of three alternating order timings',memory='array-size proxies, not measured total peak RSS'),indent=2)+'\n')
if __name__=='__main__':main()
