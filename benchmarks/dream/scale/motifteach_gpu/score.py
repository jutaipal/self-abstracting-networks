"""Score all frozen best checkpoints only after training_complete.json exists.
No outcome-dependent arm selection. Raw and validation-only CDF metrics,
official private DREAM reconstruction, paired errors, optional conditional
readout from frozen channels and interaction branch.
"""
import argparse,csv,json,sys,math
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr,spearmanr
from scipy.special import ndtr
from scipy.optimize import least_squares
from train import CNN,encode,sha,canon,atomic_json

def predict(model,x,device,batch,features=False):
    out=[];cs=[];model.eval()
    with torch.no_grad():
        for i in range(0,len(x),batch):
            a=torch.as_tensor(x[i:i+batch],device=device)
            if features:
                p,c=model(encode(a),True);cs.append(c.cpu().numpy())
            else:p=model(encode(a))
            out.append(p.cpu().numpy())
    y=np.concatenate(out).astype(float)
    return (y,np.concatenate(cs).astype(float)) if features else y

def fit_cdf(p,y,center,scale):
    b=lambda a,x:a[0]+a[1]*ndtr((x-a[2])/a[3])
    r=least_squares(lambda a:b(a,p)-y,[float(y.min()),max(float(np.ptp(y)),1.),center,scale],
        bounds=([-100,0,center-4*scale,.1*scale],[100,200,center+4*scale,20*scale]),max_nfev=100)
    if not r.success or not np.isfinite(r.x).all():raise RuntimeError('validation-only CDF fit failed')
    return r.x,b

def metrics(y,p):
    r=float(pearsonr(y,p).statistic) if np.std(p)>1e-12 else 0.
    rho=float(spearmanr(y,p).statistic) if np.std(p)>1e-12 else 0.
    return dict(mse=float(np.mean((y-p)**2)),r2=r*r,rho=rho,pearson=r)

def paired(y,p,q):
    x=(y-p)**2-(y-q)**2;d=float(x.mean());h=float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
    return d,d-h,d+h

def write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=keys,delimiter='\t');w.writeheader();w.writerows(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    a.add_argument('--batch',type=int,default=512);a.add_argument('--n-confirm',type=int,default=20000)
    a.add_argument('--smoke',action='store_true',help='64 random/confirm, no official designed metrics; execution check only')
    a.add_argument('--orth-readout',action='store_true',help='secondary frozen-channel readout comparison, up to 8192 training rows')
    a.add_argument('--followup',type=Path,default=Path(__file__).resolve().parent.parent/'motifteach_followup')
    a.add_argument('--threads',type=int,default=4);a=a.parse_args()
    run=a.run.resolve()
    complete=json.loads((run/'training_complete.json').read_text());m=json.loads((run/'manifest.json').read_text())
    parent=Path(m['parent']);sys.path.insert(0,str(parent.resolve()))
    from score_assay import private_indices,score,WEIGHT
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(a.threads);device=torch.device(a.device)
    s=np.load(parent/'scaled.npz');x=s['x'];y=s['y'];confirm=np.load(parent/'confirm.npz');ids=np.load(run/'split_ids.npz')
    assert sha(x)==m['data_hash'] and sha(y[:320000])==m['target_hash']
    expected=json.loads(Path(__file__).with_name('expected_arrays.json').read_text())
    if sha(confirm['x'])!=expected['confirm_x'] or (not a.smoke and (sha(s['xt'])!=expected['xt'] or sha(s['seqt'])!=expected['seqt'])):
        raise RuntimeError('test sequence input hash mismatch')
    assert sha(ids['train'].astype('<i8'))==m['train_ids_hash']
    vx=x[ids['val']];vy=y[ids['val']].astype(float)
    if m['permute_labels']:vy=np.random.default_rng(20261224).permutation(vy)
    nr=64 if a.smoke else 20000;nf=64 if a.smoke else a.n_confirm
    if not 1<nf<=len(confirm['x'])-8192:raise ValueError('confirm sample size invalid')
    rx=x[320000:320000+nr];fx=confirm['x'][8192:8192+nf]
    dx=np.empty((0,80),dtype=np.uint8) if a.smoke else s['xt']
    # Designed sequences and same-assay confirmation cohort have been used
    # in earlier research. No exact/RC overlap with this task/cal/val.
    seen={canon(row) for row in x[:320000]}
    for label,part in [('random',rx),('confirm',fx),('design',dx)]:
        ks={canon(row) for row in part}
        if len(ks)!=len(part) or seen.intersection(ks):raise RuntimeError(label+' exact/RC overlap')
        seen.update(ks)
    z=np.vstack([vx,rx,fx,dx]);nv=len(vx)
    slices={'validation':slice(0,nv),'random':slice(nv,nv+nr),'confirm':slice(nv+nr,nv+nr+nf),'design':slice(nv+nr+nf,None)}
    preds={};coef={};meta=[]
    if a.orth_readout:
        sys.path.insert(0,str(a.followup.resolve()))
        from readout import fit_ridge,fit_omp,rms
        # Use identical prefix on every arm; no extra label collection.
        ri=ids['train'][:min(8192,len(ids['train']))];ty=y[ids['train']].astype(float)
        if m['permute_labels']:ty=np.random.default_rng(20261223).permutation(ty)
        ty=ty[:len(ri)];tx=x[ri]
    for seed in complete['seeds']:
        for arm in complete['arms']:
            f=run/f'seed_{seed}'/arm/'best.pt';q=torch.load(f,map_location='cpu',weights_only=True)
            if q['seed']!=seed or q['arm']!=arm:raise RuntimeError('checkpoint mismatch')
            model=CNN(None,q['deep']).to(device);model.load_state_dict(q['model'])
            if a.orth_readout:p,c=predict(model,z,device,a.batch,True)
            else:p=predict(model,z,device,a.batch)
            p=p*q['sd']+q['mu'];base=f'{seed}:{arm}';preds[base+':raw']=p
            par,fn=fit_cdf(p[slices['validation']],vy,float(q['mu']),float(q['sd']))
            preds[base+':cdf']=fn(par,p);coef[base+':cdf']=par.tolist()
            meta.append(dict(seed=seed,arm=arm,best_epoch=q['epoch'],val_mse=q['val_mse']))
            if a.orth_readout:
                pt,ct=predict(model,tx,device,a.batch,True)
                cm=ct.mean(0);ss=ct.std(0);ok=ss>1e-10;cm=cm[ok];ss=ss[ok]
                X=(ct[:,ok]-cm)/ss;E=(c[:,ok]-cm)/ss;V=E[slices['validation']]
                for name,fun in [('ridge',fit_ridge),('omp',fit_omp)]:
                    r=fun(X,ty,V,vy);w,b,log=r[:3]
                    preds[base+':'+name]=E@w+b;coef[base+':'+name]=dict(weights=w.tolist(),intercept=b,mean=cm.tolist(),scale=ss.tolist(),kept=np.flatnonzero(ok).tolist(),detail=log)
                    if name=='omp':
                        B,s0,k=r[3:];coef[base+':'+name]['basis']=B.tolist();coef[base+':'+name]['increments']=s0.tolist()
                        coef[base+':'+name]['confirm_rms_cos']=rms(E[slices['confirm']]@B[:,:k]*s0[:k])
            print('Frozen predictions',base,'best epoch',q['epoch'],flush=True)
    # Preserve fixed predictions before accessing additional outcome arrays.
    np.savez_compressed(run/'predictions_local.npz',**preds);atomic_json(coef,run/'readout_calibration.json');write(run/'best_epochs.tsv',meta)
    if sha(y[320000:])!=expected['random_y'] or sha(confirm['y'])!=expected['confirm_y'] or (not a.smoke and sha(s['yt'])!=expected['yt']):
        raise RuntimeError('test outcome hash mismatch')
    ys={'validation':vy,'random':y[320000:320000+nr].astype(float),'confirm':confirm['y'][8192:8192+nf].astype(float)}
    if not a.smoke:
        ys['design']=s['yt'].astype(float);ix=private_indices(parent,s['seqt'])
    rows=[];deltas=[];subsets=[]
    for key,p in preds.items():
        seed,arm,method=key.split(':');row=dict(seed=int(seed),arm=arm,method=method,smoke=a.smoke)
        for split in ('validation','random','confirm'):
            sl=slices[split];z=metrics(ys[split],p[sl]);row.update({split+'_'+k:v for k,v in z.items()})
            if split!='validation' and arm!='task':
                d,lo,hi=paired(ys[split],p[sl],preds[f'{seed}:task:{method}'][sl])
                deltas.append(dict(seed=int(seed),arm=arm,method=method,reference='task',split=split,delta_mse=d,low95=lo,high95=hi))
        if not a.smoke:
            yt=ys['design'];pt=p[slices['design']];sc=score(yt,pt,ix)
            row['weighted_pearson']=sum(WEIGHT[k]*sc[k]['r2'] for k in WEIGHT)/sum(WEIGHT.values())
            row['weighted_spearman']=sum(WEIGHT[k]*sc[k]['rho'] for k in WEIGHT)/sum(WEIGHT.values())
            row['snv_r2']=sc['SNVs']['r2'];sn=ix['SNVs']
            row['snv_sign']=float(np.mean(np.sign(yt[sn[:,1]]-yt[sn[:,0]])==np.sign(pt[sn[:,1]]-pt[sn[:,0]])))
            for k,v in sc.items():subsets.append(dict(seed=int(seed),arm=arm,method=method,subset=k,**v))
        # Conditional sequence-level permutation control, not label-null retraining.
        yy=ys['confirm'];pp=p[slices['confirm']];aa=yy-yy.mean();bb=pp-pp.mean()
        norm=np.linalg.norm(aa)*np.linalg.norm(bb)
        if norm>1e-20:
            obs=abs(float(aa@bb/norm));g=np.random.default_rng(889);n0=sum(abs(g.permutation(aa)@bb/norm)>=obs for _ in range(199))
            row['confirm_perm_p']=(1+int(n0))/200
        else:row['confirm_perm_p']=1.
        rows.append(row);print(row,flush=True)
    write(run/'scores.tsv',rows);write(run/'paired.tsv',deltas);write(run/'subset_scores.tsv',subsets)
    atomic_json(dict(complete=True,smoke=a.smoke,n_confirm=nf,n_random=nr,n_design=len(dx),orth_readout=a.orth_readout),run/'scoring_complete.json')
    print('SCORING COMPLETE',flush=True)
if __name__=='__main__':main()
