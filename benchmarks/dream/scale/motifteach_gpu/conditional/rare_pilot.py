"""Exploratory paired-label experiment; existing DREAM catalogue is fixed."""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from run import P, CNN, features, catalog, seed_all, split_data, encode, sha, atomic_save
from semisynthetic import inject, score, selftest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ntrain',type=int,default=20000)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--device',default='cuda')
    a=p.parse_args(); selftest()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    parent=P.parent/'motifteach_pilot'
    d=np.load(parent/'scaled.npz'); x,y=d['x'],d['y']
    expected=json.loads((P/'expected_arrays.json').read_text())
    assert sha(x)==expected['x'] and sha(y[:320000])==expected['trainval_y']
    tr,_,_,_,va=split_data(x,SimpleNamespace(ntrain=a.ntrain,nval=20000,cal_n=512))
    dev=torch.device(a.device)
    X,V=[torch.as_tensor(x[i],device=dev) for i in (tr,va)]
    _,bank,_,real=catalog(parent,dev)
    # Choose distinct motif identities independently of test data and labels.
    ids=np.random.default_rng(a.seed).choice(50,8,replace=False)
    R,S=features(X,real)[:,ids],features(V,real)[:,ids]
    prev=np.array([.1,.01,.001,.01,.1,.01,.001,.01])
    strength=np.array([1.,1.,1.,0.,3.,3.,3.,0.])
    mu,sd=float(y[tr].mean()),float(y[tr].std())
    yt,yv=(y[tr]-mu)/sd,(y[va]-mu)/sd
    r=inject(R,S,yt,yv,prev,strength,a.seed)
    np.savez(a.out/'design.npz',**r,ids=ids,tr=tr,va=va,prevalence=prev,strength=strength)
    print('train counts',r['train_mask'].sum(0),'test counts',r['test_mask'].sum(0),flush=True)
    # Fail explicitly if the conditional effects cannot be identified.
    oracle=score(r['test_mask'],r['beta'],r['test_delta'])
    np.testing.assert_allclose(oracle['error'],0,atol=1e-10)
    preds={}
    for name,target in [('original',yt),('injected',r['train_y']),('permuted',yt+np.random.default_rng(a.seed+1).permutation(r['train_delta']))]:
        seed_all(a.seed); model=CNN(bank,True).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        Y=torch.as_tensor(target,dtype=torch.float32,device=dev)
        for ep in range(a.epochs):
            model.train()
            order=np.random.default_rng(a.seed+ep).permutation(len(X))
            for idx in torch.as_tensor(order,device=dev).split(128):
                opt.zero_grad(set_to_none=True)
                loss=(model(encode(X[idx]))-Y[idx]).square().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True); opt.step()
            model.eval()
            with torch.no_grad(): pred=np.concatenate([model(encode(v)).cpu().numpy() for v in V.split(256)])
            preds[name,ep]=pred
            atomic_save(model.state_dict(),a.out/f'{name}_{ep}.pt')
            print(name,ep+1,float(loss),flush=True)
    rows=[]
    for name in ('injected','permuted'):
        for ep in range(a.epochs):
            delta=preds[name,ep]-preds['original',ep]
            q=score(r['test_mask'],r['beta'],delta)
            for j in range(len(ids)):
                rows.append(dict(arm=name,epoch=ep+1,motif=int(ids[j]),prevalence=float(prev[j]),train_count=int(r['train_mask'][:,j].sum()),test_count=int(q['count'][j]),truth=float(r['beta'][j]),estimate=float(q['effect'][j]),error=float(q['error'][j])))
    (a.out/'scores.json').write_text(json.dumps(rows,indent=2))
    np.savez(a.out/'predictions.npz',**{f'{k[0]}_{k[1]}':v for k,v in preds.items()})
    (a.out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    print('COMPLETE',a.out,flush=True)

if __name__=='__main__': main()
