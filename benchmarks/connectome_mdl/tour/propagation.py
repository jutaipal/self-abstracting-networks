"""Structural stress test. One impulse per sensory ID and eight synchronous steps.
This is an assumed linear readout, not a fitted electrophysiological model.
"""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
from scipy.sparse import csr_matrix
from maps import RESULTS,annotations,decode,get_terms
from hierarchy import read, execute, expand
from argparse import ArgumentParser

def rollout(A,x,T):
    states=[x]
    for _ in range(T):
        states.append(A@states[-1])
    return states

def summary(diff,ref):
    a=(diff*diff).sum(axis=(0,1)); b=(ref*ref).sum(axis=(0,1))
    active=b>0
    rel=np.sqrt(a[active]/b[active])
    return dict(relative=float(np.sqrt(a.sum()/b.sum())),max_abs=float(np.max(np.abs(diff))),
                affected=int(np.sum(a>1e-26)),visible=int(active.sum()),
                worst_active=float(rel.max()),q95_active=float(np.quantile(rel,.95)))

def local_changes(A,states,outputs,jk):
    # Low-rank impulse superposition. For B=A+E D, perturbation at step t+1 is
    # A times the previous perturbation plus E D times the edited state.
    n=A.shape[0]; impulse=np.zeros((n,2))
    impulse[jk,[0,1]]=1
    T=len(states)-1
    resp=rollout(A,impulse,T-1)
    obs=[v[outputs] for v in resp]
    ref=np.stack([x[outputs] for x in states[1:]])
    def measure(delta,verify=False):
        use=np.flatnonzero(np.any(delta,axis=0))
        V=delta[:,use]
        local=[V@r[use] for r in resp]
        injected=[];dy=np.empty_like(ref)
        for t in range(T):
            dx=V@states[t][use]
            for s,q in enumerate(injected):
                dx+=local[t-s-1]@q
            injected.append(dx)
            dy[t]=sum(obs[t-s]@q for s,q in enumerate(injected))
        if verify:
            B=A+csr_matrix(impulse@delta)
            check=rollout(B,states[0],T)
            np.testing.assert_allclose(np.stack([x[outputs] for x in check[1:]])-ref,dy,atol=1e-12,rtol=0)
        return summary(dy,ref)
    return measure

def fit_pair(pair,ratio):
    # Orthogonal projection onto the fixed observed two-output ratio.
    r=np.array(ratio,dtype=float)
    fit=r[:,None]*((r@pair)/(r@r))
    err=np.linalg.norm(pair-fit,axis=0);size=np.linalg.norm(pair,axis=0)
    keep=np.all(pair>0,axis=0)&(err>1e-10)&(err<=.10*size+1e-12)
    return keep,fit

def run(folder,dest):
    obj=read(dest/'fly_selected.hier.json.gz')
    ids=obj['ids'];n=len(ids)
    model=decode((RESULTS/'fly_selected.cgm').read_bytes())
    w=expand(obj);np.testing.assert_array_equal(w,model.adjacency())
    types=np.array([e[0] for e in annotations(folder,ids,'fly')])
    src=np.where(types=='sensory')[0];obs=np.where(np.isin(types,['DN-VNC','DN-SEZ']))[0]
    assert (len(src),len(obs))==(430,346)
    terms=list(get_terms(model))
    seed=270115;T=8
    impulse=np.zeros((n,len(src)))
    impulse[src,np.arange(len(src))]=1
    P=csr_matrix(w.T,dtype=float)
    report={'seed':seed,'source_ids':[ids[i] for i in src],'output_ids':[ids[i] for i in obs],
            'T':T,'metrics':{},'approximations':{}}
    # Whole-network approximation on remaining edges only. Greedy in term order.
    rem=model.residual.T.astype(float)
    correction=np.zeros_like(rem)
    approx=[]
    for t,(u,outs) in enumerate(terms):
        jk=[i for i,_ in outs];r=[v for _,v in outs]
        x=rem[:,jk].T
        good,fit=fit_pair(x,r)
        if good.sum()<2:continue
        for i in np.where(good)[0]:
            correction[i,jk]=x[:,i]-fit[:,i]
            approx.append([t,ids[i],*[ids[j] for j in jk],*map(int,x[:,i]),*map(float,fit[:,i])])
            rem[i,jk]=0
    near=w-correction
    np.testing.assert_allclose(near+correction,w,rtol=0,atol=1e-12)
    report['approximate_terms']=len(set(x[0] for x in approx))
    report['approximate_edges']=len(approx)*2
    report['approximate_frobenius']=float(np.linalg.norm(correction)/np.linalg.norm(w))
    with (dest/'approximate.csv').open('w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['term','source','target_a','target_b','count_a','count_b','fit_a','fit_b'])
        wr.writerows(approx)
    records=[]
    for ix,scheme in enumerate(('receiver','sender')):
        d=np.maximum(w.sum(0 if scheme=='receiver' else 1),1)
        A=(P.multiply(1./(d[:,None] if ix==0 else d[None,:]))).tocsr()
        def normal(v,jk):
            return v/(d[jk,None] if ix==0 else d[None,:])
        def scaled(v):
            return csr_matrix(v.T/(d[:,None] if ix==0 else d[None,:]))
        states=rollout(A,impulse,T)
        ref=np.stack([s[obs] for s in states[1:]])
        stress={'terms':{}}
        # Dynamic equivalence for representative drives, using decoded bodies.
        orig=impulse[:,::40].copy()
        max_err=0.
        for t in range(1,T+1):
            orig=(execute(obj,orig.T).T/d[:,None] if ix==0 else execute(obj,(orig/d[:,None]).T).T)
            max_err=max(max_err,float(np.max(np.abs(orig-states[t][:,::40]))))
        assert max_err<1e-12
        stress['max_decoded_trajectory_error']=max_err
        for key,matrix in [('omit_corrections',near),('restore_corrections',near+correction)]:
            y=rollout(scaled(matrix),impulse,T)
            stress[key]=summary(np.stack([s[obs] for s in y[1:]])-ref,ref)
        for tid in (7,21,2):
            u,outs=terms[tid];jk=[i for i,_ in outs];r=[int(g) for _,g in outs]
            measure=local_changes(A,states,obs,jk)
            part=np.zeros((2,n))
            for i,g in u:part[:,i]=np.array(r)*g
            pair=w[:,jk].T.astype(float)
            assert (part<=pair).all()
            one=dict(targets=[ids[i] for i in jk],ratio=r,
                remove=measure(-normal(part,jk),True),
                swap_inputs=measure(normal(pair[::-1]-pair,jk),True),
                swap_this_term=measure(normal(part[::-1]-part,jk),True))
            # Independent single-pair sensitivity. May overlap other exact terms.
            chosen,fit=fit_pair(pair,r)
            change=(fit-pair)*chosen
            one['near_cells']=[ids[i] for i in np.flatnonzero(chosen)]
            one['set_near_to_ratio']=measure(normal(change,jk),True)
            bins=defaultdict(list)
            for i,g in u:bins[types[i]].append(i)
            for trial in range(39):
                rng=np.random.default_rng([seed,tid,trial])
                joint=part.copy();sep=part.copy()
                for indices in bins.values():
                    perm=rng.permutation(indices)
                    joint[:,indices]=part[:,perm]
                    sep[0,indices]=part[0,perm]
                    sep[1,indices]=part[1,rng.permutation(indices)]
                for key,repl in [('together',joint),('separate',sep)]:
                    np.testing.assert_array_equal(np.sort(repl,axis=1),np.sort(part,axis=1))
                    assert np.array_equal(repl>0,part>0)
                    effect=measure(normal(repl-part,jk),trial==0)
                    records.append(dict(scheme=scheme,term=tid,draw=trial,placement=key,**effect))
            for key in ('together','separate'):
                rr=[row['relative'] for row in records if row['term']==tid and row['scheme']==scheme and row['placement']==key]
                one[key]=dict(median=float(np.median(rr)),lo=float(min(rr)),hi=float(max(rr)))
            stress['terms'][tid]=one
        report['metrics'][scheme]=stress
        print(scheme,'decoded',max_err,'global',stress['omit_corrections'],flush=True)
    with (dest/'placements.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(records)
    (dest/'dynamics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('stats',type=Path)
    args=ap.parse_args()
    run(args.folder,args.stats)
