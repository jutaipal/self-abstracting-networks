"""New experiment, reusing the unchanged original CNN and training helpers."""
import argparse,sys,os,time,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P))
from train import CNN,atomic_save,atomic_json,journal,sha,seed_all,split_data,catalog,eval_val,fit_phase
from teacher import Teacher,encode,conditioned,profile_targets,centered_unit
from evidence import crossfit,selftest
import numpy as np
import torch
import torch.nn.functional as F

ARMS=('task','full_fixed','full_weak','evidence_weak','evidence_medium','shuffled_weights','decoy_weak')
@torch.no_grad()
def features(X,bank,batch=256):
    # One RC-collapsed best score per motif; nucleotide and dinucleotide
    # fractions in each quarter as nuisance variables.
    result=[];m=len(bank)//2
    mask=bank.var(1,unbiased=False)>.01
    for x in X.split(batch):
        u=encode(x);q=F.conv1d(u,bank*mask[:,None,:]).amax(2)
        q=torch.maximum(q[:,:m],q[:,m:])
        mono=u.reshape(len(x),4,4,20).mean(-1).flatten(1)
        din=F.one_hot((4*x[:,:-1].long()+x[:,1:].long()),16).float().mean(1)
        result.append(torch.cat([q,mono,din],1).cpu().numpy())
    return np.concatenate(result).astype(np.float64)

def weighted_loss(t,x,a,w):
    zz=conditioned(a,x,t.mean,t.sd);v=profile_targets(x.detach(),t.bank)
    n,m,S,W=v.shape
    with torch.no_grad():
        q=t.candidate(v,zz.detach(),0)
        # Keep same top-two gate as previous full teaching. Weight *after*
        # selection to isolate reliability from changed match selection.
        vals,idx=q.flatten(1).topk(2,dim=1)
        hit=torch.isfinite(vals)&(vals>t.threshold['full'])
        ni=torch.arange(n,device=x.device)[:,None].expand_as(idx)[hit]
        ix=idx[hit];mi=ix//S;si=ix%S;ww=w[ni,mi%(m//2)]
        keep=ww>0;ni=ni[keep];mi=mi[keep];si=si[keep];ww=ww[keep]
        mask=t.masks[0][mi];target=centered_unit(v[ni,mi,si]*t.sign[mi,None],mask)
    if len(ni)==0:return a.sum()*0,0,0.
    u=centered_unit(zz.unfold(1,W,1)[ni,si],mask)
    # Normalize by ALL original matches, not selected weight sum: absolute
    # evidence strength matters; low reliability cannot increase another hit.
    loss=((u-target).square().sum(-1)*ww).sum()/hit.sum().clamp_min(1)
    return loss,len(ni),float(ww.sum())

def normdot(a,b):
    na=sum(x.square().sum() for x in a if x is not None)
    nb=sum(x.square().sum() for x in b if x is not None)
    dot=sum(x.mul(y).sum() for x,y in zip(a,b) if x is not None and y is not None)
    return float(na.sqrt()),float(nb.sqrt()),float(dot)

def fit(a,seed,arm,model,t,X,y,V,vy,B,C,fold,weights,mu,sd):
    out=a.out/f'seed_{seed}'/arm;out.mkdir(parents=True,exist_ok=True)
    par=list(model.parameters());opt=torch.optim.AdamW(par,lr=a.fine_lr,weight_decay=a.wd)
    vm,vr=eval_val(model,V,vy);best=vm;start=0
    def checkpoint(ep,f):
        atomic_save(dict(model=model.state_dict(),epoch=ep,val_mse=vm,mu=mu,sd=sd,arm=arm,seed=seed,deep=True,optimizer=opt.state_dict(),best=best),f)
    last=out/'last.pt'
    if last.exists():
        if not a.resume:raise FileExistsError(last)
        r=torch.load(last,map_location=X.device,weights_only=True);model.load_state_dict(r['model']);opt.load_state_dict(r['optimizer']);start=r['epoch'];best=r['best']
    else:
        checkpoint(0,out/'best.pt');journal(out/'epochs.jsonl',dict(seed=seed,arm=arm,epoch=0,val_mse=vm,val_r2=vr))
    cap={'full_weak':.02,'evidence_weak':.02,'evidence_medium':.1,'shuffled_weights':.02,'decoy_weak':.02}.get(arm)
    for ep in range(start,a.fine_epochs):
        st=time.monotonic()
        if arm!='task':
            t.fit_conditional(model,B,a.cal_batch);t.calibrate(model,C,seed+10000+ep,a.cal_batch)
        model.train();order=torch.as_tensor(np.random.default_rng(seed+100000+ep).permutation(len(X)),device=X.device)
        nb=(len(X)+a.batch-1)//a.batch
        sums=dict(task=0.,teacher=0.,hits=0,weight=0.,ratio=0.,cos=0.,grad_batches=0,steps=0)
        for k,idx in enumerate(order.split(a.batch)):
            x=encode(X[idx]);yy=y[idx];opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(x),yy);sums['task']+=float(loss.detach())*len(idx)
            gt=torch.autograd.grad(loss,par,allow_unused=True)
            rate=0.;gg=[None]*len(par)
            if arm!='task':
                n=min(a.teach_n,len(idx));u=x[:n].detach().requires_grad_(True)
                g,=torch.autograd.grad(model(u).sum(),u,create_graph=True)
                tl,nh,ww=weighted_loss(t,u,(g*u).sum(1),weights[fold[idx[:n]]])
                sums['teacher']+=float(tl.detach());sums['hits']+=nh;sums['weight']+=ww
                if nh:
                    gg=torch.autograd.grad(tl,par,allow_unused=True)
                    nt,ng,dot=normdot(gt,gg)
                    rate=a.lam*min(1.,(ep*nb+k+1)/nb)
                    if cap is not None:rate=min(rate,cap*nt/max(ng,1e-20))
                    if ng>0 and nt>0:
                        sums['ratio']+=rate*ng/nt;sums['cos']+=dot/(nt*ng);sums['grad_batches']+=1
            for p,g,h in zip(par,gt,gg):
                p.grad=(g if h is None else rate*h if g is None else g+rate*h)
            torch.nn.utils.clip_grad_norm_(par,10.,error_if_nonfinite=True);opt.step();sums['steps']+=1
            if k==0 or (k+1)%a.progress_every==0 or k+1==nb:
                print(seed,arm,ep+1,k+1,nb,'hits',sums['hits'],'elapsed',round(time.monotonic()-st,1),flush=True)
        vm,vr=eval_val(model,V,vy)
        if not np.isfinite(vm):raise RuntimeError('nonfinite validation MSE')
        row=dict(seed=seed,arm=arm,epoch=ep+1,val_mse=vm,val_r2=vr,seconds=time.monotonic()-st,task_mse=sums['task']/len(X),teacher_loss=sums['teacher']/nb,hits=sums['hits'],weight_sum=sums['weight'],mean_active_grad_ratio=sums['ratio']/max(1,sums['grad_batches']),mean_active_grad_cos=sums['cos']/max(1,sums['grad_batches']),active_grad_batches=sums['grad_batches'],steps=sums['steps'])
        if vm<best:best=vm;checkpoint(ep+1,out/'best.pt')
        checkpoint(ep+1,last);journal(out/'epochs.jsonl',row);print(json.dumps(row,allow_nan=False),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=P.parent/'motifteach_pilot');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--seeds',default='1729,9071,12011')
    p.add_argument('--arms',default=','.join(ARMS));p.add_argument('--ntrain',type=int,default=20000);p.add_argument('--nval',type=int,default=5000)
    p.add_argument('--cal-n',type=int,default=512);p.add_argument('--cal-batch',type=int,default=32);p.add_argument('--batch',type=int,default=128);p.add_argument('--teach-n',type=int,default=16)
    p.add_argument('--warm-epochs',type=int,default=5);p.add_argument('--fine-epochs',type=int,default=6);p.add_argument('--lr',type=float,default=.002);p.add_argument('--fine-lr',type=float,default=.001);p.add_argument('--wd',type=float,default=.0001);p.add_argument('--lam',type=float,default=.2)
    p.add_argument('--eval-batch',type=int,default=512);p.add_argument('--progress-every',type=int,default=50);p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true')
    a=p.parse_args();a.parent=a.parent.resolve();a.out=a.out.resolve();a.shallow=False;a.permute_labels=False
    seeds=list(map(int,a.seeds.split(',')));arms=a.arms.split(',')
    if not (set(arms)<=set(ARMS) and 'task' in arms and len(set(arms))==len(arms) and len(set(seeds))==len(seeds) and a.ntrain>=128 and a.cal_n>=64 and 0<a.nval<=20000 and 0<a.teach_n<=a.batch and a.warm_epochs>=1 and a.fine_epochs>=1):raise ValueError('invalid configuration')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    selftest();d=np.load(a.parent/'scaled.npz');xx,yy=d['x'],d['y']
    expected=json.loads((P/'expected_arrays.json').read_text());assert sha(xx)==expected['x'] and sha(yy[:320000])==expected['trainval_y']
    tr,bg,ca,au,va=split_data(xx,a);mu=float(yy[tr].mean());sd=float(yy[tr].std());device=torch.device(a.device)
    X,V,B,C,A=[torch.as_tensor(xx[i],device=device) for i in (tr,va,bg,ca,au)];y=torch.tensor((yy[tr]-mu)/sd,device=device);vy=torch.tensor((yy[va]-mu)/sd,device=device)
    mt,bank,sign,real=catalog(a.parent,device);_,_,_,decoy=catalog(a.parent,device,481)
    R=features(X,real);sg=sign[:len(sign)//2].cpu().numpy();yn=y.cpu().numpy()
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='resume'}
    manifest.update(data_hash=sha(xx),target_hash=sha(yy[:320000]),train_ids_hash=sha(tr.astype('<i8')),torch_version=str(torch.__version__),code_hashes={str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(__file__),Path(__file__).with_name('evidence.py'),P/'train.py',P/'teacher.py')})
    a.out.mkdir(parents=True,exist_ok=True);mf=a.out/'manifest.json'
    if mf.exists():
        if not a.resume or json.loads(mf.read_text())!=manifest:raise RuntimeError('manifest differs, use matching resume arguments/new output')
    else:atomic_json(manifest,mf);np.savez(a.out/'split_ids.npz',train=tr,bg=bg,cal=ca,audit=au,val=va)
    teachers={k:Teacher(v,sign) for k,v in [('real',real),('decoy',decoy)]}
    for t in teachers.values():t.fit_sequence(B,a.cal_batch)
    for seed in seeds:
        rng=np.random.default_rng(seed+802);f=rng.permutation(np.arange(len(X))%3);fold=torch.tensor(f,device=device)
        ev=crossfit(R,yn,f,sg);null=crossfit(R,rng.permutation(yn),f,sg)
        weights=np.array([v['weights'] for v in ev]);perm=weights[:,rng.permutation(weights.shape[1])]
        atomic_json(dict(fold_seed=seed+802,evidence=ev,label_permutation=null,positive_counts=[int(np.count_nonzero(w)) for w in weights],null_counts=[int(np.count_nonzero(v['weights'])) for v in null],permuted_weights=perm.tolist()),a.out/f'evidence_{seed}.json')
        print(seed,'positive weights',np.count_nonzero(weights,axis=1),'null', [np.count_nonzero(v['weights']) for v in null],flush=True)
        seed_all(seed);model=CNN(bank,True).to(device)
        warm=fit_phase(a,seed,'warm',model,teachers['real'],mt,X,y,V,vy,B,C,A,a.out,True,mu,sd)
        state=torch.load(warm,map_location=device,weights_only=True)['model']
        for arm in arms:
            seed_all(seed+9);model=CNN(None,True).to(device);model.load_state_dict(state)
            w=weights if arm.startswith('evidence') else perm if arm=='shuffled_weights' else np.ones_like(weights)
            fit(a,seed,arm,model,teachers['decoy' if arm=='decoy_weak' else 'real'],X,y,V,vy,B,C,fold,torch.as_tensor(w,device=device,dtype=torch.float32),mu,sd)
    atomic_json(dict(complete=True,seeds=seeds,arms=arms),a.out/'training_complete.json')
    print('TRAINING COMPLETE; validation-only pilot',flush=True)
if __name__=='__main__':main()
