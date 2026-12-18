#!/usr/bin/env python3
"""CPT004: evidence memory across repeated, changing numerical tasks."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'daytime'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'daytime_prospective'))
from residual_proposals import *
from collections import defaultdict

METHODS=('fresh','one_se','two_se','consecutive','pool','context_pool','frozen')
PHASES=(('repeat',12),('joint_only',8),('repeat',12),('replacement',8),('repeat',12))
def schedule(mode):
    states=[c for c,n in PHASES for _ in range(n)]
    if mode=='stable':states=['repeat']*len(states)
    return states

def value(x,T,P,order,c):
    t,req=true_task(x,T,P,order,c)
    return (.30 if c!='joint_only' else .28)*t,req

def context(z,y):
    # Train-only residual fingerprint relative to a shared intercept (not the
    # current state); standardized correlations of main/polynomial columns.
    F=poly(z,True);F-=F.mean(0)
    r=y-y.mean();s=np.linalg.norm(F,axis=0)*max(r.std(),1e-8)
    h=F.T@r/np.maximum(s,1e-8)
    return h

def pooled(current,past,ctx,t,contextual):
    # Current and up to 6 past measurements of this directed transition.
    # All measured attempts recorded, not just failures. Decay is fixed.
    m,se=current
    weights=[1.];ms=[m];ses=[se]
    for ts,old,om,ose in past:
        w=2**(-(t-ts)/10.)
        if contextual:
            cos=float(ctx@old/max(np.linalg.norm(ctx)*np.linalg.norm(old),1e-12))
            if cos<.50:continue
            w*=cos**2
        weights.append(w);ms.append(om);ses.append(ose)
    w=np.array(weights);v=np.array(ms);s=np.array(ses)
    return float(w@v/w.sum()),float(np.linalg.norm(w*s)/w.sum()),len(w)-1

def fit_reference(F,y,V,vy,T,R):
    # Scale floor uses previous-task unlabeled designs only. The penalty in
    # original units cannot vanish merely because a small batch has tiny spread.
    n,d=F.shape
    if d==0:return fit_arrays(F,y,V,vy,T)
    m=F.mean(0);ym=y.mean()
    scale=np.maximum(np.maximum(F.std(0),R if R.ndim==1 else R.std(0)),1e-8)
    Z=(F-m)/scale
    c=np.linalg.solve(Z.T@Z+4*np.eye(d),Z.T@(y-ym))/scale
    ic=ym-m@c
    ops=int(2*n*d*d+2*n*d+2*d**3/3+2*len(V)*d)
    return float(np.mean((y-ic-F@c)**2)),(vy-ic-V@c)**2,ic+T@c,1+d,ops

def run(seed,mode,A,p,T,P,order,k,initial,noise,reference=None):
    rnd=np.random.default_rng(np.random.SeedSequence([seed,6012,('stable','switch','transient').index(mode)]))
    def draw(n):return (rnd.random((n,len(P)))<P).astype(float)
    space=subset_space(k);mapping=match_groups(A,T)
    E=draw(1500);e=(E-p)@A
    state={m:initial for m in METHODS};hist={m:defaultdict(list) for m in METHODS};last={m:None for m in METHODS}
    old_state={m:None for m in METHODS};rows=[];seq=schedule(mode)
    # Fixed transient one-batch alternate task on observed samples; independent
    # stable test truth unchanged. This is deliberate batch shift, not iid noise.
    bursts={4,8,24,28,44,48}
    for t,c in enumerate(seq):
        observed=c
        if mode=='transient' and t in bursts:observed='joint_only'
        X,V=draw(56),draw(48);z,w=(X-p)@A,(V-p)@A
        f,_=value(X,T,P,order,observed);vf,_=value(V,T,P,order,observed);truth,required=value(E,T,P,order,c)
        y=f+rnd.normal(0,noise,len(X));vy=vf+rnd.normal(0,noise,len(V))
        ctx=context(z,y)
        cache={}
        def get(q):
            if q not in cache:
                if reference is None:cache[q]=fit_subset(z,y,w,vy,e,q)
                else:cache[q]=Fit(q,*fit_reference(design(z,q),y,design(w,q),vy,design(e,q),reference[q]))
            return cache[q]
        for method in METHODS:
            old=state[method];cur=get(old);fcur=cur;top=[];memory_used=0;slots=0;pooled_m=None;pooled_se=None;delta=None;se=None
            if method=='fresh':
                # No carried structure choice; train rank candidates, select from
                # top3 by one-SE validation simplicity, with no incumbent veto.
                top=sorted([get(q) for q in space],key=lambda f:(f.train_loss,len(f.subset),f.subset))[:3]
                cur=pick_smallest(top)
                slots=len(space)
            elif method!='frozen':
                F=design(z,old)
                if reference is None:_,_,pred,_,_=fit_arrays(F,y,design(w,old),vy,F)
                else:_,_,pred,_,_=fit_reference(F,y,design(w,old),vy,F,reference[old])
                props,_=propose(z,y-pred,space,old,'joint_moments',None)
                top=[get(q) for q in props];slots=1+len(props)
                # Pick a challenger only on training data with small penalty;
                # one independent validation contrast drives decision.
                chal=min(top,key=lambda f:(f.train_loss+2*noise**2*f.coefficients/len(y),len(f.subset),f.subset))
                d=fcur.val_losses-chal.val_losses;delta=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
                key=(old,chal.subset)
                passes=delta>max(.003,se)
                if method=='two_se':passes=delta>max(.003,2*se)
                elif method=='consecutive':
                    passes=passes and last[method]==key
                    last[method]=key if delta>max(.003,se) else None
                elif method in ('pool','context_pool'):
                    bank=hist[method]
                    pooled_m,pooled_se,memory_used=pooled((delta,se),bank[key],ctx,t,method=='context_pool')
                    # New positive evidence necessary, but past evidence can
                    # both support and veto the new edit. No permanent veto.
                    passes=delta>.003 and pooled_m>max(.003,pooled_se)
                    bank[key].append((t,ctx.copy(),delta,se))
                    bank[key]=bank[key][-6:]
                    # Bound total history to most recent 48 comparisons.
                    while sum(map(len,bank.values()))>48:
                        first=min((a for a in bank if bank[a]),key=lambda a:bank[a][0][0])
                        bank[first].pop(0)
                if passes:cur=chal
            else:slots=1
            state[method]=cur.subset
            rep={mapping[i][0] for i in cur.subset if i in mapping and mapping[i][1]>.5}
            good=set(required)<=rep
            changed=old!=cur.subset
            reverse=changed and old_state[method]==cur.subset
            stable=t>0 and c==seq[t-1]
            risk=float(np.mean((cur.test_pred-truth)**2))
            rows.append(dict(seed=seed,mode=mode,batch=t,truth_state=c,observed_state=observed,method=method,
                iid_excess=risk,relative_excess=risk/max(float(np.var(truth)),1e-10),
                both_represented=int(good),changed=int(changed),bad_edit=int(changed and not good),
                stable_reverse=int(reverse and stable),stable=int(stable),memory_used=memory_used,
                memory_records=sum(map(len,hist[method].values())),memory_float_proxy=sum(map(len,hist[method].values()))*(len(ctx)+3),
                candidate_fits=slots,initial_subset=','.join(map(str,old)),selected_subset=','.join(map(str,cur.subset)),
                validation_delta=delta,validation_se=se,pooled_delta=pooled_m,pooled_se=pooled_se))
            old_state[method]=old
    return rows

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--first',type=int,default=68602);a.add_argument('--seeds',type=int,default=12);a.add_argument('--noise',type=float,default=2.5);a.add_argument('--out',type=Path,default=Path('sequence_results'));a.add_argument('--reference-scale',action='store_true');a=a.parse_args()
    rows=[]
    for seed in range(a.first,a.first+a.seeds):
        A,p,T,P,order,k,sec=learn_source(seed)
        rnd=np.random.default_rng(np.random.SeedSequence([seed,6701]))
        X,V,E=[(rnd.random((n,len(P)))<P).astype(float) for n in (700,250,1000)]
        f,_=value(X,T,P,order,'repeat');v,_=value(V,T,P,order,'repeat')
        y=f+rnd.normal(0,1.5,len(X));vy=v+rnd.normal(0,1.5,len(V))
        z,w,e=(X-p)@A,(V-p)@A,(E-p)@A
        initial=pick_smallest([fit_subset(z,y,w,vy,e,q) for q in subset_space(k)]).subset
        # Only a per-term scale summary is needed after the previous task.
        reference={q:design(z,q).std(0) for q in subset_space(k)} if a.reference_scale else None
        for mode in ('stable','switch','transient'):rows+=run(seed,mode,A,p,T,P,order,k,initial,a.noise,reference)
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    g=defaultdict(list)
    for r in rows:g[r['mode'],r['method']].append(r)
    means=[]
    for (mode,m),rr in sorted(g.items()):
        v=dict(mode=mode,method=m,n_seeds=a.seeds,n_batches=len(rr)//a.seeds)
        for key in ('iid_excess','relative_excess','both_represented','changed','bad_edit','stable_reverse','memory_used','memory_records','memory_float_proxy','candidate_fits'):
            v[key]=float(np.mean([r[key] for r in rr]))
        clean=[r for r in rr if r['truth_state']==r['observed_state']]
        v['clean_iid_excess']=float(np.mean([r['iid_excess'] for r in clean]))
        recovery=[r for r in rr if mode!='stable' and r['batch'] in [12,13,20,21,32,33,40,41]]
        v['first2_after_switch_risk']=float(np.mean([r['iid_excess'] for r in recovery])) if recovery else None
        means.append(v)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,noise=a.noise,train=56,val=48,stage1_noise=1.5,phases=PHASES,source_n=2400,modes=['stable','switch','transient'],methods=METHODS,history_max=48,half_life=10,reference_scale=a.reference_scale),indent=2)+'\n')
if __name__=='__main__':main()
