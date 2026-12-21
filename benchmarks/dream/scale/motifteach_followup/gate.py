"""Training-only calibration, validation-only audit of motifteach's match gate.
No expressions or test labels are used. Circular shift and base/position
conditional shift are intentionally different null approximations.
"""
import json,csv,sys
from pathlib import Path
import numpy as np
from frozen import *
sys.path.insert(0,str(PARENT.resolve()))
from motifteach.filters import pwm_filters
B=50
RNG=20261221
def attributions(x,d):
    return np.concatenate([calc(encode(x[i:i+16]),d['model'],True)[2] for i in range(0,len(x),16)])
def targets(x,bank):
    v=np.lib.stride_tricks.sliding_window_view(x,W,axis=1)
    return bank[:,v,np.arange(W)].transpose(1,0,2,3)
def get_scores(x,bank,att,means,sds,sign,theta,rng):
    # All modes use exactly the same circular shift for each sequence.
    n=len(x);shift=rng.integers(19,62,size=n)
    ind=(np.arange(L)[None,:]+shift[:,None])%L
    mu=means[np.arange(L)[None,:],x];sd=sds[np.arange(L)[None,:],x]
    residual=(att-mu)/sd
    variants={'actual':att,'shifted':np.take_along_axis(att,ind,axis=1),
        'base_conditional_shift':mu+sd*np.take_along_axis(residual,ind,axis=1)}
    acc={k:{m:[] for m in ['original','seq95_positive','seq99_positive','seq99_signed']} for k in variants}
    mi={k:[] for k in variants}
    for i in range(0,n,8):
        t=targets(x[i:i+8],bank).astype(np.float32);raw=t.sum(-1)
        t-=t.mean(-1,keepdims=True);t/=np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1e-8)
        eligible95=raw>=theta[0,:,None]; eligible99=raw>=theta[1,:,None]
        for name,a in variants.items():
            w=np.lib.stride_tricks.sliding_window_view(a[i:i+8],W,axis=1).copy()
            w-=w.mean(-1,keepdims=True);w/=np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1e-8)
            r=np.einsum('nmsw,nsw->nms',t,w,optimize=True)
            for mode,r2 in [('original',r),('seq95_positive',np.where(eligible95,r,-2.)),
                ('seq99_positive',np.where(eligible99,r,-2.)),
                ('seq99_signed',np.where(eligible99,r*sign[None,:,None],-2.))]:
                acc[name][mode].append(r2.max(1))
            mi[name].append(np.where(eligible99,r*sign[None,:,None],-2.).argmax(1))
    return {k:{m:np.concatenate(v) for m,v in a.items()} for k,a in acc.items()},{k:np.concatenate(v) for k,v in mi.items()}
def conditional_moments(x,a):
    cnt=np.zeros((L,4));mu=np.zeros_like(cnt);var=np.zeros_like(cnt)
    for b in range(4):
        ix=(x==b); cnt[:,b]=ix.sum(0);mu[:,b]=(a*ix).sum(0)/np.maximum(cnt[:,b],1)
        var[:,b]=((a-mu[:,b])**2*ix).sum(0)/np.maximum(cnt[:,b],1)
    assert cnt.min()>10;floor=np.sqrt(np.mean(var))*.1
    return mu,np.sqrt(var+floor**2)
def main():
    d=load_checkpoint(); x=np.load(PARENT/'scaled.npz')['x'];check(d,x[:12])
    i=np.random.default_rng(RNG).permutation(300000)
    bg=x[i[:384]];cal=x[i[384:768]];va=x[300000:300512]
    # Known catalogue discovered from 300k; only train windows used to estimate
    # empirical score percentiles. Not a binding p-value or shuffled sequence model.
    spec=json.loads((PARENT/'dream_residual_leashed_model.json').read_text())
    pfm=[np.asarray(v).T for v in spec['pfm_effective']]
    bank=pwm_filters(pfm,width=W,strands=2,scale=1.)
    sign=np.tile(np.asarray([v['sign'] for v in spec['motifs']]),2)
    assert bank.shape==(2*B,4,W) and np.isin(sign,[-1,1]).all()
    scores=np.concatenate([targets(bg[j:j+16],bank).sum(-1) for j in range(0,len(bg),16)],0)
    th=np.quantile(scores.transpose(1,0,2).reshape(2*B,-1),[.95,.99],axis=1,method='higher')
    a=attributions(bg,d);mu,sd=conditional_moments(bg,a)
    print('Training score percentiles and base/position moment estimates complete',flush=True)
    c,ci=get_scores(cal,bank,attributions(cal,d),mu,sd,sign,th,np.random.default_rng(RNG+1))
    v,vi=get_scores(va,bank,attributions(va,d),mu,sd,sign,th,np.random.default_rng(RNG+2))
    print('Frozen calibration and validation scores computed',flush=True)
    rows=[];limits={}
    for mode in c['actual']:
        # Per-sequence max across windows and eligible motifs: approximate
        # sequence familywise criterion under conditional-shift null.
        nul=c['base_conditional_shift'][mode].max(1)
        kth=int(np.ceil((len(nul)+1)*.95))-1; k=float(np.sort(nul)[min(kth,len(nul)-1)])
        limits[mode]=k
        for split,s in [('calibration',c),('validation',v)]:
            for name,a in s.items():
                for label,threshold in [('fixed_06',.6),('fixed_08',.8),('calibrated_seq_max_95',k)]:
                    h=a[mode]>threshold
                    row=dict(mode=mode,split=split,profile=name,threshold_method=label,threshold=threshold,
                        n_sequences=len(h),accepted_windows=int(h.sum()),window_rate=float(h.mean()),
                        sequence_rate=float(h.any(1).mean()))
                    if mode=='seq99_signed':
                        ids= (ci if split=='calibration' else vi)[name][h]%B
                        row['matched_distinct_motifs']=len(np.unique(ids))
                    else:row['matched_distinct_motifs']=''
                    rows.append(row)
    with open('gate.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    np.savez_compressed('gate_parameters.npz',seq_cutoff=th,conditional_mean=mu,conditional_sd=sd,sign=sign)
    Path('gate_thresholds.json').write_text(json.dumps(limits,indent=2)+'\n')
    for r in rows:
        if r['split']=='validation' and (r['threshold_method']=='calibrated_seq_max_95' or (r['mode']=='original' and r['threshold_method']=='fixed_06') or (r['mode']=='seq99_signed' and r['threshold_method']=='fixed_06')):print(r,flush=True)
if __name__=='__main__':main()
