"""Column-shuffled PWM controls preserving width, nucleotide columns,
information content and reverse complements. Same real and decoy cohorts,
each bank has its own train-window quantile and conditional-shift calibration.
Only the residual seq99 signed gate is scored here. Three fixed decoy banks
are exploratory, not a motif-level FDR estimate.
"""
from gate import *
def decision(x,z,bank,cut,sign):
    out=[]
    for off in range(0,len(x),8):
        T=targets(x[off:off+8],bank).astype(np.float32)
        S=T.sum(-1);T-=T.mean(-1,keepdims=True);T/=np.maximum(np.linalg.norm(T,axis=-1,keepdims=True),1e-8)
        u=np.lib.stride_tricks.sliding_window_view(z[off:off+8],W,axis=1).copy()
        u-=u.mean(-1,keepdims=True);u/=np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1e-8)
        c=np.einsum('nmsw,nsw->nms',T,u,optimize=True)*sign[None,:,None]
        out.append(np.where(S>=cut[:,None],c,-2.).max(1))
    return np.concatenate(out)
def main():
    d=load_checkpoint();x=np.load(PARENT/'scaled.npz')['x']
    i=np.random.default_rng(RNG).permutation(300000);bg=x[i[:384]];ca=x[i[384:768]];ve=x[300512:301024]
    P=dict(np.load('gate_parameters.npz'));spec=json.loads((PARENT/'dream_residual_leashed_model.json').read_text())
    pfm=[np.asarray(v).T for v in spec['pfm_effective']]
    z={}
    for name,xx,seed in [('calibration',ca,RNG+3),('validation',ve,RNG+4)]:
        a=attributions(xx,d);mu=P['conditional_mean'][np.arange(L)[None,:],xx];sd=P['conditional_sd'][np.arange(L)[None,:],xx]
        u=(a-mu)/sd;ind=(np.arange(L)[None,:]+np.random.default_rng(seed).integers(19,62,size=(len(xx),1)))%L
        z[name]=(u,np.take_along_axis(u,ind,axis=1))
    results=[]
    for label,seed in [('real',None),('decoy1',661),('decoy2',662),('decoy3',663)]:
        if seed is None:p=pfm
        else:
            g=np.random.default_rng(seed);p=[v[:,g.permutation(v.shape[1])] for v in pfm]
        b=pwm_filters(p,width=W,strands=2,scale=1.)
        raw=np.concatenate([targets(bg[j:j+16],b).sum(-1) for j in range(0,len(bg),16)])
        cut=np.quantile(raw.transpose(1,0,2).reshape(2*B,-1),.99,axis=1,method='higher')
        null=decision(ca,z['calibration'][1],b,cut,P['sign']).max(1)
        k=float(np.sort(null)[int(np.ceil((len(null)+1)*.95))-1])
        h=[]
        for kind,u in [('actual',z['validation'][0]),('conditional_shift',z['validation'][1])]:
            h.append(decision(ve,u,b,cut,P['sign'])>k)
        a,b1=h;ra=a.any(1);rb=b1.any(1);dd=ra.astype(float)-rb.astype(float);av=float(dd.mean());h95=1.96*dd.std(ddof=1)/np.sqrt(len(dd))
        row=dict(bank=label,seed=seed,threshold=k,actual_sequence_rate=float(ra.mean()),null_sequence_rate=float(rb.mean()),
            actual_window_rate=float(a.mean()),null_window_rate=float(b1.mean()),delta=av,low95=av-h95,high95=av+h95)
        results.append(row);print(row,flush=True)
    with open('decoy_gate.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t');w.writeheader();w.writerows(results)
    assert abs(results[0]['actual_sequence_rate']-.4140625)<1e-12
    print('PASS exact same-seed reproduction of real-bank residual gate',flush=True)
if __name__=='__main__':main()
