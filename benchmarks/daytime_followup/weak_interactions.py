#!/usr/bin/env python3
"""CPT005: weak residual interaction detection at a fixed validation budget."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'daytime'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'daytime_prospective'))
from residual_proposals import *
from collections import defaultdict
METHODS=('base','joint_unguarded','joint_1se','joint_2se','joint_replicated','marginal_1se','train_fit_1se','raw_1se')
AMPLITUDES=(0.,.5,1.,2.,4.,8.)
SIZES=(60,160,400)

def rank_residual(F,base,res):
    # Residualize all proposed terms against base on TRAIN, then normalize.
    B=np.column_stack((np.ones(len(base)),base))
    q=np.linalg.svd(B,full_matrices=False)
    U=q[0][:,q[1]>1e-8]
    F=F-U@(U.T@F)
    return np.abs(F.T@res)/np.maximum(np.linalg.norm(F,axis=0),1e-10)

def stage2(seed,A,p,T,P,order,k,init):
    mapping=match_groups(A,T);truepair=tuple(sorted(order[-2:]))
    rnd=np.random.default_rng(np.random.SeedSequence([seed,6881]))
    X,V,E=[(rnd.random((n,len(P)))<P).astype(float) for n in (400,120,1800)]
    z,w,e=(X-p)@A,(V-p)@A,(E-p)@A
    bx,bv,be=(design(q,init) for q in (z,w,e))
    u,v,h=[(q-P)@T for q in (X,V,E)]
    tx,tv,te=[true_task(q,T,P,order,'repeat')[0] for q in (X,V,E)]
    interaction=[q[:,truepair[0]]*q[:,truepair[1]] for q in (u,v,h)]
    noiseX=rnd.normal(0,1.5,len(X));noiseV=rnd.normal(0,1.5,len(V))
    pairs=list(itertools.combinations(range(k),2))
    # Exclude pair already in the base, since it is not a residual mechanism.
    pairs=[q for q in pairs if not set(q)<=set(init)]
    ga,gb=np.array(pairs).T
    gx,gv,ge=[q[:,ga]*q[:,gb] for q in (z,w,e)]
    ra,rb=np.triu_indices(len(P),1)
    rawx,rawv,rawe=[(q-p)[:,ra]*(q-p)[:,rb] for q in (X,V,E)]
    B=np.column_stack((np.ones(len(E)),be))
    rh=interaction[2]-B@np.linalg.lstsq(B,interaction[2],rcond=None)[0]
    rhden=max(float(rh@rh),1e-10)
    rows=[]
    for amp in AMPLITUDES:
        yfull=tx+amp*interaction[0]+noiseX;vy=tv+amp*interaction[1]+noiseV;truth=te+amp*interaction[2]
        for n in SIZES:
            y=yfull[:n];B=bx[:n]
            base=fit_arrays(B,y,bv,vy,be)
            _,_,train_pred,_,_=fit_arrays(B,y,bv,vy,B)
            res=y-train_pred
            joint=int(np.argmax(rank_residual(gx[:n],B,res)))
            marg=rank_residual(z[:n],B,res)
            marginal=int(np.argmax(marg[ga]**2+marg[gb]**2))
            raw=int(np.argmax(rank_residual(rawx[:n],B,res)))
            cache={}
            def get(i,raw=False):
                key=(i,raw)
                if key not in cache:
                    g1,g2,g3=(rawx,rawv,rawe) if raw else (gx,gv,ge)
                    cache[key]=fit_arrays(np.column_stack((B,g1[:n,i])),y,np.column_stack((bv,g2[:,i])),vy,np.column_stack((be,g3[:,i])))
                return cache[key]
            full=min(range(len(pairs)),key=lambda i:get(i)[0])
            for method in METHODS:
                if method=='base':
                    chosen=None;f=base;passed=False;imp=None;se=None;israw=False;ident=False;proposed=False
                else:
                    israw=method=='raw_1se'
                    chosen=raw if israw else marginal if method=='marginal_1se' else full if method=='train_fit_1se' else joint
                    f=get(chosen,israw)
                    diff=base[1]-f[1];imp=float(diff.mean());se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
                    mult=2 if method=='joint_2se' else 1
                    passed=imp>max(.003,mult*se)
                    if method=='joint_unguarded':passed=True
                    if method=='joint_replicated':
                        # Same 120 validation samples, independent 60/60 halves.
                        # Require positive evidence in both, plus pooled 1SE.
                        passed=passed and diff[:60].mean()>0 and diff[60:].mean()>0
                    proposed=True
                    ident=(not israw and all(j in mapping and mapping[j][1]>.5 for j in pairs[chosen])
                           and tuple(sorted(mapping[j][0] for j in pairs[chosen]))==truepair)
                    if not passed:f=base
                pred=f[2];beta=float((pred-base[2])@rh/rhden)
                risk=float(np.mean((pred-truth)**2));baserisk=float(np.mean((base[2]-truth)**2))
                rows.append(dict(seed=seed,n_train=n,amplitude=amp,method=method,
                    iid_excess=risk,incremental_gain=baserisk-risk,accepted=int(passed),
                    correct_proposal=int(ident),true_pair_recovered=int(amp>0 and passed and ident),false_accept=int(passed and (amp==0 or (not israw and not ident))),
                    projected_incremental_coef=beta,coefficient_abs_error=abs(beta-amp),
                    validation_gain=imp,validation_se=se,proposal=(','.join(map(str,(ra[chosen],rb[chosen]) if israw else pairs[chosen])) if proposed else ''),
                    candidate_fits=(len(pairs)+1 if method=='train_fit_1se' else 2 if proposed else 1),base_size=len(init),
                    true_pair_sd=float(np.std(interaction[2]))))
    return rows

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--first',type=int,default=68702);a.add_argument('--seeds',type=int,default=12);a.add_argument('--out',type=Path,default=Path('weak_results'));a=a.parse_args()
    rows=[]
    for seed in range(a.first,a.first+a.seeds):
        A,p,T,P,order,k,sec=learn_source(seed)
        rng=np.random.default_rng(np.random.SeedSequence([seed,2291]))
        X,V,E=[(rng.random((n,len(P)))<P).astype(float) for n in (700,250,1000)]
        f,_=true_task(X,T,P,order,'repeat');v,_=true_task(V,T,P,order,'repeat')
        y=f+rng.normal(0,1.5,len(X));vy=v+rng.normal(0,1.5,len(V))
        z,w,e=(X-p)@A,(V-p)@A,(E-p)@A
        init=pick_smallest([fit_subset(z,y,w,vy,e,q) for q in subset_space(k)]).subset
        rows+=stage2(seed,A,p,T,P,order,k,init)
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    g=defaultdict(list)
    for r in rows:g[r['n_train'],r['amplitude'],r['method']].append(r)
    means=[]
    for (n,amp,m),rr in sorted(g.items()):
        v=dict(n_train=n,amplitude=amp,method=m,n=len(rr))
        for key in ('iid_excess','incremental_gain','accepted','correct_proposal','true_pair_recovered','false_accept','projected_incremental_coef','coefficient_abs_error','candidate_fits','true_pair_sd'):
            v[key]=float(np.mean([r[key] for r in rr]))
        means.append(v)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,n_train=SIZES,amplitudes=AMPLITUDES,methods=METHODS,noise=1.5,nval=120,repl_val=[60,60],test_n=1800),indent=2)+'\n')
if __name__=='__main__':main()
