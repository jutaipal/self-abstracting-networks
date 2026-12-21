"""Post-audit exploratory gate: remove base/position mean and scale before
matching observed-base PWM profiles. Audit on the OTHER half of the original
validation (still a previously reused validation cohort, not a blind test).
Calibrate on the same training-only calibration sequences as gate.py.
"""
from gate import *
def scores(x,d,bank,pars,rng):
    a=attributions(x,d);m=pars['conditional_mean'][np.arange(L)[None,:],x]
    s=pars['conditional_sd'][np.arange(L)[None,:],x];z=(a-m)/s
    i=(np.arange(L)[None,:]+rng.integers(19,62,size=(len(x),1)))%L
    decoy=np.take_along_axis(z,i,axis=1)
    out={m:{k:[] for k in ('all_signed','seq95_signed','seq99_signed')} for m in ('actual','conditional_shift')}
    for off in range(0,len(x),8):
        T=targets(x[off:off+8],bank).astype(np.float32)
        S=T.sum(-1);T-=T.mean(-1,keepdims=True);T/=np.maximum(np.linalg.norm(T,axis=-1,keepdims=True),1e-8)
        for mode,q in [('actual',z),('conditional_shift',decoy)]:
            u=np.lib.stride_tricks.sliding_window_view(q[off:off+8],W,axis=1).copy()
            u-=u.mean(-1,keepdims=True);u/=np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1e-8)
            c=np.einsum('nmsw,nsw->nms',T,u,optimize=True)*pars['sign'][None,:,None]
            for name,c1 in [('all_signed',c),('seq95_signed',np.where(S>=pars['seq_cutoff'][0,:,None],c,-2.)),
                    ('seq99_signed',np.where(S>=pars['seq_cutoff'][1,:,None],c,-2.))]:
                out[mode][name].append(c1.max(1))
    return {m:{k:np.concatenate(v) for k,v in a.items()} for m,a in out.items()}
def main():
    d=load_checkpoint();xx=np.load(PARENT/'scaled.npz')['x']
    i=np.random.default_rng(RNG).permutation(300000);ca=xx[i[384:768]];ve=xx[300512:301024]
    cat=json.loads((PARENT/'dream_residual_leashed_model.json').read_text());bank=pwm_filters([np.asarray(v).T for v in cat['pfm_effective']],width=W,strands=2,scale=1.)
    P=dict(np.load('gate_parameters.npz'))
    c=scores(ca,d,bank,P,np.random.default_rng(RNG+3));v=scores(ve,d,bank,P,np.random.default_rng(RNG+4))
    # Compare on identical sequences and identical shifts with the unresidualized gate.
    for xx,a,seed in [(ca,c,RNG+3),(ve,v,RNG+4)]:
        raw,_=get_scores(xx,bank,attributions(xx,d),P['conditional_mean'],P['conditional_sd'],P['sign'],P['seq_cutoff'],np.random.default_rng(seed))
        a['actual']['raw_seq99_signed']=raw['actual']['seq99_signed']
        a['conditional_shift']['raw_seq99_signed']=raw['base_conditional_shift']['seq99_signed']
    rows=[];paired=[]
    for mode in c['actual']:
        null=c['conditional_shift'][mode].max(1);k=float(np.sort(null)[int(np.ceil((len(null)+1)*.95))-1])
        for split,a in [('calibration',c),('validation',v)]:
            for label,t in [('fixed_06',.6),('fixed_08',.8),('calibrated_seq_max_95',k)]:
                real=(a['actual'][mode]>t).any(1);fake=(a['conditional_shift'][mode]>t).any(1)
                u=real.astype(float)-fake.astype(float);delta=float(u.mean());h=1.96*u.std(ddof=1)/np.sqrt(len(u))
                paired.append(dict(mode=mode,split=split,threshold_method=label,threshold=t,n=len(u),
                    actual_only=int((real&~fake).sum()),null_only=int((fake&~real).sum()),
                    delta=delta,low95=delta-h,high95=delta+h))
            for kind,S in a.items():
                for label,t in [('fixed_06',.6),('fixed_08',.8),('calibrated_seq_max_95',k)]:
                    h=S[mode]>t;rows.append(dict(mode=mode,split=split,profile=kind,threshold_method=label,threshold=t,
                        n=len(h),windows=int(h.sum()),window_rate=float(h.mean()),sequence_rate=float(h.any(1).mean())))
    with open('residual_gate.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    with open('residual_gate_paired.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]),delimiter='\t');w.writeheader();w.writerows(paired)
    for r in rows:
        if r['split']=='validation' and r['threshold_method']=='calibrated_seq_max_95':print(r,flush=True)
if __name__=='__main__':main()
