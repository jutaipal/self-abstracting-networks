from pathlib import Path
import os,time,json,copy
import numpy as np
import torch
from data import M,C,W
from models import onehot,scan,Net,objective

def atomic(path,writer):
    tmp=path.with_name(path.name+'.tmp')
    writer(tmp)
    os.replace(tmp,path)
def dump(path,obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False)))
def tensor(x,device):
    return torch.as_tensor(x,device=device)
def batches(x,bs):
    for i in range(0,len(x),bs):yield x[i:i+bs]
@torch.no_grad()
def features(x,f,bs):
    return torch.cat([scan(onehot(tensor(t,f.device)),f) for t in batches(x,bs)])

def train(job,method,config,train_x,train_y,val_x,val_y,filters,seed,timing,shuffle,observe):
    device=filters.device
    bs=config['batch']
    n=len(train_x)
    rng=np.random.default_rng(seed+500)
    start=time.perf_counter()
    torch.manual_seed(seed+500)
    if method=='C':
        z=features(train_x,filters,bs)
        v=features(val_x,filters,bs)
        mu=z.mean(0)
        std=z.std(0).clamp_min(.01)
        z=(z-mu)/std
        v=(v-mu)/std
        a=z.T@z/n
        rhs=z.T@tensor(train_y,device)/n
        best=float('inf')
        for lam in [.001,.01,.1,1.,10.]:
            b=torch.linalg.solve(a+lam*torch.eye(M,device=device),rhs)
            loss=float(((v@b-tensor(val_y,device))**2).mean())
            if loss<best:best,coef,reg=loss,b,lam
        info=dict(val=best,ridge=reg,fit_s=time.perf_counter()-start,params=M*C,
                  steps=0,history=[],best_epoch=0)
        @torch.no_grad()
        def predict(x,emb=False):
            preds=[]; acts=[]
            for part in batches(x,bs):
                t=(features(part,filters,bs)-mu)/std
                preds.append(t@coef)
                if emb:acts.append(t)
            return (torch.cat(preds).cpu().numpy(),torch.cat(acts).cpu().numpy() if emb else None)
        return predict,coef.cpu().numpy(),info

    anchor=onehot(tensor(train_x[:32],device))
    model=Net(method,filters,anchor).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    teacher=filters
    if shuffle:
        # Preserve each PWM's width and padding and rebuild its reverse complement.
        t=filters[:M].clone()
        for i,z in enumerate(filters[:M].cpu().numpy()):
            idx=np.flatnonzero(np.any(z!=0,axis=0))
            t[i,:,idx]=filters[i,:,rng.permutation(idx)]
        teacher=torch.cat([t,t.flip((1,2))])
    y=tensor(train_y,device)
    vy=tensor(val_y,device)
    epochs=config['epochs']
    ck=job/'checkpoint.pt'
    history=[]; first=0; best=float('inf'); epoch_best=0; spent=0.
    if ck.exists():
        state=torch.load(ck,map_location=device,weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        first=state['epoch']
        history=state['history']
        best=state['val']; best_model=state['best']
        epoch_best=state['best_epoch']; spent=state['spent']
        print('resume epoch',first,flush=True)
    for epoch in range(first,epochs):
        model.train()
        order=np.random.default_rng([seed,epoch,912]).permutation(n)
        teach_stats=[]; losses=[]
        # Late intervention starts halfway through the fixed budget.
        warm=0 if timing=='early' else epochs//2
        for it,idx in enumerate(batches(order,bs)):
            step=epoch*((n+bs-1)//bs)+it
            weight=min(1.,max(0.,epoch-warm+(it+1)/((n+bs-1)//bs)))
            opt.zero_grad(set_to_none=True)
            loss,stat=objective(model,onehot(tensor(train_x[idx],device)),y[idx],teacher,weight,step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach()*len(idx))
            if stat is not None:teach_stats.append(stat)
        model.eval()
        with torch.no_grad():
            b=model.effective()
            pred=torch.cat([model(onehot(tensor(t,device)),b)[0] for t in batches(val_x,bs)])
            val=float(((vy-pred)**2).mean())
        if not np.isfinite(val):raise FloatingPointError('nonfinite validation loss')
        stats=torch.stack(teach_stats).mean(0).tolist() if teach_stats else [None,None]
        history.append(dict(epoch=epoch+1,train_objective=float(sum(losses)/n),val=val,
                            profile=stats[0],hit_fraction=stats[1]))
        if epoch+1 in {max(1,epochs//2),epochs}:
            observe(model,b,epoch+1)
        if val<best:
            best=val; best_model=copy.deepcopy(model.state_dict()); epoch_best=epoch+1
        elapsed=time.perf_counter()-start+spent
        print(f'  epoch {epoch+1}/{epochs} val {val:.5g} best {best:.5g} fit {elapsed:.1f}s',flush=True)
        state=dict(model=model.state_dict(),opt=opt.state_dict(),epoch=epoch+1,
                   history=history,val=best,best=best_model,best_epoch=epoch_best,spent=elapsed)
        atomic(ck,lambda p:torch.save(state,p))
    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():b=model.effective().detach()
    info=dict(val=best,fit_s=time.perf_counter()-start+spent,params=sum(t.numel() for t in model.parameters()),
              best_epoch=epoch_best,history=history,steps=epochs*((n+bs-1)//bs))
    @torch.no_grad()
    def predict(x,emb=False):
        preds=[]; acts=[]
        for part in batches(x,bs):
            p,z,_=model(onehot(tensor(part,device)),b)
            preds.append(p)
            if emb:acts.append(z)
        return torch.cat(preds).cpu().numpy(),torch.cat(acts).cpu().numpy() if emb else None
    return predict,b.cpu().numpy(),info
