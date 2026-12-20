"""Fixed exploratory evaluation, no fitting or selection on held-out outcomes."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from pilot import CNN,pred,mean_corr,encode,mt,M,K,W
from score_assay import private_indices,corr,paired
from fast_predict import native

def key(a):
    z=np.ascontiguousarray(a,dtype=np.uint8)
    b=z.tobytes();r=(3-z[::-1]).tobytes()
    return min(b,r)

def teacher_diag(model,anchors,x):
    bank=torch.tensor(mt.pwm_filters(anchors,width=W,strands=2,scale=1.))
    n=64; vals=[]
    g=torch.Generator().manual_seed(501)
    for i in range(0,n,8):
        u=encode(x[i:i+8]).requires_grad_();p=model(u);gr,=torch.autograd.grad(p.sum(),u)
        at=(gr*u).sum(1).detach()
        with torch.no_grad():
            t=mt.profile_targets(u.detach(),bank); t=t-t.mean(-1,keepdim=True)
            tn=t.norm(dim=-1)
            # random circular rotation preserves each profile's local structure and amplitude,
            # breaking positional association with the given sequence except periodic chance.
            shift=torch.randint(19,62,(len(u),1),generator=g)
            z=at.gather(1,(torch.arange(at.shape[1])[None,:]+shift)%at.shape[1])
            for kind,a in [('actual',at),('shifted',z)]:
                w=a.unfold(1,W,1);w=w-w.mean(-1,keepdim=True)
                r=(w[:,None]*t).sum(-1)/(w[:,None].norm(dim=-1)*tn+1e-8)
                for count in (5,50):
                    ix=list(range(count))+list(range(M,M+count));b=r[:,ix].amax(1)
                    for thr in (.6,.8,.9):
                        vals.append(dict(kind=kind,motifs=count,threshold=thr,hit=float((b>thr).float().mean())))
    return pd.DataFrame(vals).groupby(['kind','motifs','threshold'],as_index=False).hit.mean()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=4);args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    z=np.load('scaled.npz');r=np.load('confirm.npz')
    tx,ty=z['x'],z['y'];ty=ty.astype(float);xt,yt=z['xt'],z['yt'].astype(float)
    # confirm cohort is the previously reserved 75k cohort, not used in these fits.
    fx,fy=r['x'][:4096],r['y'][:4096].astype(float)
    selected=set(map(key,tx))
    assert not selected.intersection(map(key,fx))
    assert not set(map(key,xt)).intersection(map(key,fx))
    assert len(set(map(key,fx)))==len(fx)
    # Use fixed sample of the official private SNV contrasts, not an official leaderboard score.
    ids=private_indices(Path('.'),z['seqt']);pairs=ids['SNVs']
    ii=np.random.default_rng(20261220).choice(len(pairs),2000,replace=False);pairs=pairs[ii];ix,inv=np.unique(pairs,return_inverse=True);pidx=inv.reshape(-1,2)
    ds=yt[pairs[:,1]]-yt[pairs[:,0]]
    x=np.vstack([tx[300000:301024],tx[320000:322000],fx,xt[ix]])
    sl={'val':slice(0,1024),'random':slice(1024,3024),'confirm':slice(3024,7120),'snv':slice(7120,None)}
    y={'val':ty[300000:301024],'random':ty[320000:322000],'confirm':fy}
    cat=json.loads(Path('dream_residual_leashed_model.json').read_text());anchors=[np.array(p).T for p in cat['pfm_effective']]
    target=mt.pwm_filters(anchors,width=W,strands=1,scale=.1)
    def center(w):return (w-w.mean(1,keepdims=True)).reshape(len(w),-1)
    def cosine(a,b):
        a=center(a);b=center(b);a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12); b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
        return a@b.T
    rows=[];preds={};diags=[]
    for file in sorted(Path('.').glob('*.pt')):
        s=torch.load(file,map_location='cpu',weights_only=True)
        if s['arm']=='pwm_warm':continue
        m=CNN();m.load_state_dict(s['model']);p,c=native(m,x);p=p*s['std']+s['mu'];c=c*s['std']
        out=dict(arm=s['arm'],seed=s['seed'],n=s['n'])
        for k,b in y.items():
            o=corr(b,p[sl[k]]);out.update({k+'_'+name:value for name,value in o.items()})
        d=p[sl['snv']][pidx[:,1]]-p[sl['snv']][pidx[:,0]]
        out.update(snv_r2=float(pearsonr(ds,d).statistic**2),snv_sign=float(np.mean(np.sign(ds)==np.sign(d))))
        rr,ma,active,amp,csd=mean_corr(c[sl['confirm']])
        out.update(contrib_rms_cos=rr,contrib_mean_abs_cos=ma,active=active,mean_contrib_sd=amp,total_contrib_sd=csd)
        a=cosine(m.filters.detach().numpy()[:M],target)
        out.update(anchor_mean_cos=float(np.mean(np.diag(a))),anchor_top1=float(np.mean(a.argmax(1)==np.arange(M))))
        # Permute independent sequence labels conditional on frozen predictions, not SNV pairs.
        g=np.random.default_rng(881);obs=pearsonr(fy,p[sl['confirm']]).statistic
        a=fy-fy.mean();b=p[sl['confirm']]-p[sl['confirm']].mean();norm=np.linalg.norm(a)*np.linalg.norm(b)
        null=np.array([np.dot(g.permutation(a),b)/norm for j in range(199)])
        out.update(confirm_pearson=float(obs),label_perm_p=float((1+np.sum(np.abs(null)>=abs(obs)))/(1+len(null))))
        rows.append(out);preds[(s['seed'],s['arm'])]=p
        if s['arm'] in ('pwm','teach','teach_orth','null_taught_orth'):
            dg=teacher_diag(m,anchors,tx[300000:300128]);dg.insert(0,'arm',s['arm']);dg.insert(0,'seed',s['seed']);diags.append(dg)
        print(json.dumps(out),flush=True)
    df=pd.DataFrame(rows);df.to_csv('scores.tsv',sep='\t',index=False)
    if diags:pd.concat(diags).to_csv('gate_diagnostics.tsv',sep='\t',index=False)
    pr=[]
    for (seed,name),p in preds.items():
        if name in ('pwm','pwm_warm','random','null_taught_orth') or (seed,'pwm') not in preds:continue
        q=preds[(seed,'pwm')]
        for k in ('random','confirm'):
            a,b,c=paired(y[k],p[sl[k]],q[sl[k]])
            pr.append(dict(seed=seed,arm=name,reference='pwm',split=k,delta_mse=a,low95=b,high95=c))
    pd.DataFrame(pr).to_csv('paired.tsv',sep='\t',index=False)
    print(df[['arm','seed','confirm_mse','confirm_r2','snv_r2','snv_sign','contrib_rms_cos','active','anchor_mean_cos']].to_string(index=False))
if __name__=='__main__':main()
