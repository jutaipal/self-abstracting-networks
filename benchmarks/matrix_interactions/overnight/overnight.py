#!/usr/bin/env python3
"""Time-budgeted matrix interaction experiments. No test-based selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(k,'2')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import argparse, csv, json, math, signal, time, traceback, hashlib, platform, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from train_matrix_cnn import data, MatrixCNN, MLP, evaluate, D

STOP=False
OPS=SOLVES=CANDIDATES=0
def charge(n):
    global OPS
    OPS+=int(n)
def solve(G,h):
    global SOLVES
    SOLVES+=1; n=len(G);charge(2*n**3/3+2*n*n)
    return np.linalg.solve(G,h)
class StopRun(Exception): pass

def stop(sig,frame):
    global STOP
    STOP=True

def atomic_json(path,x):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(path)

def save(path,x):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(x,tmp);tmp.replace(path)

def write_tsv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,delimiter='\t');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def choose_device(d):
    if d=='auto':return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if d=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if d=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
    return d

# Same feature scores, support thresholds, bank budgets and ridge penalties
# as the numerical JS reference. All fitting is based on train/validation only.
def features(x,bank,pairs):
    x=x.astype(np.float64,copy=False)
    parts=[np.ones((len(x),1)),x[:,bank]]
    if len(pairs):
        a,b=np.asarray(pairs).T;parts.append(x[:,a]*x[:,b])
    return np.column_stack(parts)

def ridge(F,y,lam=1):
    charge(2*len(F)*F.shape[1]**2+2*F.size);G=F.T@F;G.flat[::len(G)+1]+=lam;G[0,0]-=lam
    return solve(G,F.T@y)

def score(x,r):
    charge(3*x.size);c=x.sum(0);s=np.abs(x.T@(r-r.mean()))/np.sqrt(np.maximum(c*(1-c/len(r)),1));s[c<4]=-1
    return s

def grow(x,y,budget=64,recursive=True):
    bank=[];r=y.copy();rounds=4 if recursive else 1
    for _ in range(rounds):
        s=score(x,r);s[bank]=-np.inf;bank.extend(np.argsort(-s,kind='stable')[:budget//rounds].tolist());f=features(x,bank,[]);r=y-f@ridge(f,y,5);charge(2*f.size)
    return bank

def pair_candidates(x,r,bank,allow_new=False):
    global CANDIDATES
    out=[];seen=set();bs=set(bank)
    for a in bank:
        ix=x[:,a]>0;na=ix.sum()
        if not na:continue
        z=x[ix];rr=r[ix];charge(3*z.size+len(x));c=z.sum(0);h=z.T@rr
        for b in range(D):
            if a==b or (not allow_new and b not in bs) or c[b]<8 or na-c[b]<4:continue
            key=tuple(sorted((a,b)))
            if key in seen:continue
            seen.add(key);CANDIDATES+=1;charge(12);s=abs(h[b]-c[b]*rr.mean())/math.sqrt(max(c[b]*(1-c[b]/na),1));out.append((s,key))
    return [p for _,p in sorted(out,key=lambda x:-x[0])]

def extend(x,y,v,vy,bank,conditional=False):
    bank=list(bank);f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    if conditional:
        for a,b in pair_candidates(x,r,bank,True):
            if a in bank and b in bank:continue
            for j in (a,b):
                if j not in bank:bank.append(j)
            if len(bank)>=72:break
        f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    candidates=pair_candidates(x,r,bank)[:16];pairs=[]
    # Cache all sufficient statistics once; exact subset ridge refits.
    F0=features(x,bank,candidates);V0=features(v,bank,candidates);charge(2*len(F0)*F0.shape[1]**2+2*F0.size);G=F0.T@F0;h=F0.T@y;G.flat[::len(G)+1]+=1;G[0,0]-=1
    base=list(range(1+len(bank)));selected=[]
    def trial(indices):
        k=base+[len(base)+i for i in indices];b=solve(G[np.ix_(k,k)],h[k]);charge(2*len(V0)*len(k));return np.mean((V0[:,k]@b-vy)**2),b
    best,b=trial([])
    for _ in range(6):
        if STOP:raise StopRun
        choices=[(trial(selected+[i]),i) for i in range(len(candidates)) if i not in selected]
        if not choices:break
        (loss,newb),i=min(choices,key=lambda z:z[0][0])
        if loss>=best-.001:break
        selected.append(i);best,b=loss,newb
    return bank,[candidates[i] for i in selected],b

class Sparse(nn.Module):
    def __init__(self,bank,pairs,coef):
        super().__init__();self.register_buffer('bank',torch.tensor(bank,dtype=torch.long));self.register_buffer('pairs',torch.tensor(pairs,dtype=torch.long).reshape(-1,2));self.coef=nn.Parameter(torch.tensor(coef,dtype=torch.float32))
    def forward(self,x):
        out=self.coef[0]+x[:,self.bank]@self.coef[1:1+len(self.bank)]
        if len(self.pairs):out=out+(x[:,self.pairs[:,0]]*x[:,self.pairs[:,1]])@self.coef[1+len(self.bank):]
        return out

class Hybrid(nn.Module):
    """Jointly tunable sparse feature path and free residual CNN/attention."""
    def __init__(self,bank,pairs,coef,width,attention):
        super().__init__();self.structured=Sparse(bank,pairs,coef);self.free=MatrixCNN(width,attention)
        # Preserve fitted structured prediction exactly at initialization.
        nn.init.zeros_(self.free.head[-1].weight);nn.init.zeros_(self.free.head[-1].bias);nn.init.zeros_(self.free.skip.weight);nn.init.zeros_(self.free.skip.bias)
    def forward(self,x):return self.structured(x)+self.free(x)

class Factorized(nn.Module):
    """Unrestricted low-rank quadratic control (no supplied feature identities)."""
    def __init__(self,width):
        super().__init__();self.linear=nn.Linear(D,1);self.u=nn.Parameter(torch.randn(D,width)*.03);self.v=nn.Parameter(torch.randn(D,width)*.03)
    def forward(self,x):
        # Remove diagonal quadratic terms, which are additive for binary inputs.
        return self.linear(x).squeeze(1)+((x@self.u)*(x@self.v)).sum(1)-x@(self.u*self.v).sum(1)

def device_rng(device):
    if device=='cuda':return torch.cuda.get_rng_state()
    if device=='mps' and hasattr(torch.mps,'get_rng_state'):return torch.mps.get_rng_state()
    return None

def restore_device_rng(device,r):
    if r is None:return
    if device=='cuda':torch.cuda.set_rng_state(r)
    elif device=='mps' and hasattr(torch.mps,'set_rng_state'):torch.mps.set_rng_state(r)

def predict(m,x,dev):
    m.eval()
    with torch.inference_mode():return torch.cat([m(z.to(dev)).cpu() for z in torch.as_tensor(x,dtype=torch.float32).split(256)]).numpy()

def new_model(cfg,bank):
    torch.manual_seed(cfg['seed'])
    kind=cfg['model'];w=cfg['width']
    if kind=='mlp':return MLP(w)
    if kind=='quadratic':return Factorized(w)
    if kind.startswith('hybrid'):return Hybrid(*bank,w,kind=='hybrid_attention')
    return MatrixCNN(w,kind=='attention')

def summarize(root):
    rows=[]
    for p in sorted(root.glob('*/summary.json')):
        try:r=json.loads(p.read_text());c=r.get('config',{});rows.append(dict(run=p.parent.name,method=c.get('name',c.get('model')),seed=c.get('seed'),condition=c.get('condition'),status=r.get('status','complete'),epochs=r.get('epochs',0),best_epoch=r.get('best_epoch',0),seconds=r.get('seconds',0),parameters=r.get('parameters'),best_val_mse=r.get('best_val_mse'),iid_excess_mse=r.get('iid_excess_mse'),iid_mse=r.get('iid_mse'),main_recovered=r.get('main_recovered'),pair_recovered=r.get('pair_recovered'),pair1=(r.get('pair_effects') or [None]*3)[0],pair2=(r.get('pair_effects') or [None]*3)[1],pair3=(r.get('pair_effects') or [None]*3)[2],null_main_rms=r.get('null_main_rms'),null_pair_rms=r.get('null_pair_rms'),first_40_3_seconds=r.get('first_40_3_seconds'),first_risk_01_seconds=r.get('first_risk_01_seconds'),**{k:r.get(k) for k in ["estimated_fit_flops","best_fit_flops","best_seconds","optimizer_steps","linear_solves","candidate_scores","first_40_3_flops","first_risk_01_flops","validation_flops"]}))
        except (ValueError,KeyError):continue
    write_tsv(root/'leaderboard.tsv',rows)
    groups={}
    for r in rows:groups.setdefault((r['condition'],r['method']),[]).append(r)
    means=[]
    for (cond,m),v in sorted(groups.items()):
        q=dict(condition=cond,method=m,n_seeds=len(v))
        for k in ['iid_excess_mse','iid_mse','main_recovered','pair_recovered','seconds','parameters','best_val_mse','estimated_fit_flops','best_fit_flops','best_seconds','optimizer_steps','first_40_3_flops','first_risk_01_flops']:
            z=[r[k] for r in v if r[k] is not None];q[k]=float(np.mean(z)) if z else None
        q["n_40_3_reached"]=sum(r["first_40_3_flops"] is not None for r in v);q["n_risk_01_reached"]=sum(r["first_risk_01_flops"] is not None for r in v);means.append(q)
    write_tsv(root/'means.tsv',means)
    return rows

def baseline_suite(root,seed,condition,splits,ids,beta,pairs,gamma,deadline):
    x,y,_=splits[0];v,vy,_=splits[1];x=x.astype(np.float64);y=y.astype(np.float64);v=v.astype(np.float64);vy=vy.astype(np.float64)
    cache=root/f'{condition}_{seed}_conditional_pairs'/'structure.json'
    if cache.exists() and all((root/f'{condition}_{seed}_{n}'/'summary.json').exists() for n in ['one_pass','recursive','one_pass_pairs','recursive_pairs','conditional_pairs','oracle','recursive72_pairs']):
        b=json.loads(cache.read_text());return b['bank'],b['pairs'],b['coef']
    global OPS,SOLVES,CANDIDATES
    for name in ['one_pass','recursive','one_pass_pairs','recursive_pairs','conditional_pairs','recursive72_pairs','oracle']:
        if STOP or time.monotonic()>=deadline:raise StopRun
        out=root/f'{condition}_{seed}_{name}';out.mkdir(exist_ok=True);t0=time.monotonic()
        if (out/'summary.json').exists():continue
        OPS=SOLVES=CANDIDATES=0
        bank0=grow(x,y,recursive=False) if name.startswith("one_pass") else None
        bank1=grow(x,y) if name in ("recursive","recursive_pairs","conditional_pairs") else None
        if name=='oracle':bank,pp=ids,pairs[:3];b=ridge(features(x,bank,pp),y)
        elif name in ['one_pass','recursive']:
            bank=bank0 if name=='one_pass' else bank1;pp=[];b=ridge(features(x,bank,pp),y)
        else:
            bank,pp,b=extend(x,y,v,vy,bank0 if name=='one_pass_pairs' else grow(x,y,72) if name=='recursive72_pairs' else bank1, name=='conditional_pairs')
        bank=list(map(int,bank));pp=[list(map(int,p)) for p in pp];b=np.asarray(b).tolist();m=Sparse(bank,pp,b)
        val=float(np.mean((predict(m,v,'cpu')-vy)**2));result=evaluate(m,splits,ids,beta,pairs,gamma,'cpu',out)
        atomic_json(out/'structure.json',dict(bank=bank,pairs=pp,coef=b));result.update(config=dict(name=name,model=name,seed=seed,condition=condition),status='complete',seconds=time.monotonic()-t0,parameters=len(b),best_val_mse=val,epochs=0,best_epoch=0,bank_size=len(bank),pair_count=len(pp),estimated_fit_flops=OPS,linear_solves=SOLVES,candidate_scores=CANDIDATES,best_fit_flops=OPS,best_seconds=time.monotonic()-t0);
        for key,hit in [('40_3',result['main_recovered']==40 and result['pair_recovered']==3),('risk_01',result['iid_excess_mse']<=.1)]:
            if hit:result.update({f'first_{key}_seconds':result['best_seconds'],f'first_{key}_flops':OPS,f'first_{key}_epoch':0})
        atomic_json(out/'summary.json',result);summarize(root)
    b=json.loads(cache.read_text());return b['bank'],b['pairs'],b['coef']

def forward_flops(model,device):
    ops=0
    def hook(m,inp,out):
        nonlocal ops
        if isinstance(m,nn.Conv1d):ops+=2*out.numel()*(m.in_channels//m.groups)*m.kernel_size[0]
        elif isinstance(m,nn.Linear):ops+=2*out.numel()*m.in_features
        elif isinstance(m,nn.MultiheadAttention):
            b,l,c=inp[0].shape;ops+=2*(4*b*l*c*c+2*b*l*l*c)
        elif isinstance(m,Sparse):ops+=2*(len(m.bank)+len(m.pairs))+len(m.pairs)
        elif isinstance(m,Factorized):ops+=6*D*m.u.shape[1]+3*m.u.shape[1]
    hooks=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,(nn.Conv1d,nn.Linear,nn.MultiheadAttention,Sparse,Factorized))]
    model.eval()
    with torch.inference_mode():model(torch.zeros((1,D),device=device))
    for h in hooks:h.remove()
    return int(ops)

def train_slice(root,cfg,splits,ids,beta,pairs,gamma,structure,device,deadline,cap,seconds,bar,start):
    out=root/f'{cfg["condition"]}_{cfg["seed"]}_{cfg["name"]}';out.mkdir(exist_ok=True);ck=out/'last.pt'
    m=new_model(cfg,structure).to(device);opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);rng=np.random.default_rng(cfg['seed'])
    ff=forward_flops(m,device);params=sum(p.numel() for p in m.parameters() if p.requires_grad)
    X,y,_=splits[0];V,vy,_=splits[1];X=torch.as_tensor(X,device=device);y=torch.as_tensor(y,device=device);V=torch.as_tensor(V,device=device)
    epoch=steps=0;best=float('inf');be=0;spent=0.;flops=valops=bf=0;bs=0.;milestones={};best_state=None
    if ck.exists():
        s=torch.load(ck,map_location='cpu',weights_only=False)
        if s['config']!=cfg:raise ValueError(f'Configuration mismatch: {out}')
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.bit_generator.state=s['rng'];torch.set_rng_state(s['torch_rng']);restore_device_rng(device,s.get('device_rng'))
        epoch,steps,best,be,spent,flops,valops,bf,bs,best_state,milestones=[s[k] for k in ('epoch','steps','best','be','spent','flops','valops','bf','bs','best_state','milestones')]
    else:
        if cfg['model'].startswith('hybrid'):
            init=json.loads((root/f'{cfg["condition"]}_{cfg["seed"]}_conditional_pairs'/'summary.json').read_text());flops=int(init['estimated_fit_flops']);spent=init['seconds'];best=float(np.mean((predict(m,V,device)-vy)**2));valops+=ff*len(V);bf=flops;bs=spent;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            for key,hit in [('40_3',init['main_recovered']==40 and init['pair_recovered']==3),('risk_01',init['iid_excess_mse']<=.1)]:
                if hit:milestones[key]=(bs,bf,0)
        (out/'history.tsv').write_text('epoch\ttrain_mse\tval_mse\tseconds\toptimizer_steps\testimated_fit_flops\tvalidation_flops\n')
    slice_end=min(deadline,time.monotonic()+seconds)
    while epoch<cap and not STOP and time.monotonic()<slice_end:
        t0=time.monotonic();m.train();total=0.
        for ix in np.array_split(rng.permutation(len(X)),math.ceil(len(X)/cfg['batch'])):
            ix=torch.as_tensor(ix,device=device);opt.zero_grad(set_to_none=True);loss=F.mse_loss(m(X[ix]),y[ix]);loss.backward();opt.step();total+=float(loss.detach().item())*len(ix);steps+=1;flops+=3*ff*len(ix)
        epoch+=1;val=float(np.mean((predict(m,V,device)-vy)**2));valops+=ff*len(V)
        if not math.isfinite(val):raise RuntimeError('Nonfinite validation loss')
        spent+=time.monotonic()-t0
        if val<best:best=val;be=epoch;bf=flops;bs=spent;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        with (out/'history.tsv').open('a') as f:f.write(f'{epoch}\t{total/len(X):.8f}\t{val:.8f}\t{spent:.6f}\t{steps}\t{flops}\t{valops}\n')
        bar.set_postfix_str(f'{cfg["name"]} {cfg["seed"]} ep={epoch} best={best:.3f}');bar.n=min(bar.total,time.monotonic()-start);bar.refresh()
    if best_state is None:return False
    state=dict(config=cfg,epoch=epoch,steps=steps,best=best,be=be,spent=spent,flops=flops,valops=valops,bf=bf,bs=bs,best_state=best_state,model={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},optimizer=opt.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),device_rng=device_rng(device),milestones=milestones)
    m.load_state_dict(best_state);result=evaluate(m,splits,ids,beta,pairs,gamma,device,out)
    for key,hit in [('40_3',result['main_recovered']==40 and result['pair_recovered']==3),('risk_01',result['iid_excess_mse']<=.1)]:
        if hit and key not in milestones:milestones[key]=(bs,bf,be)
    state['milestones']=milestones;save(ck,state);save(out/'best.pt',best_state)
    result.update(config=cfg,status='complete' if epoch>=cap else 'partial',epochs=epoch,best_epoch=be,seconds=spent,best_seconds=bs,parameters=params,best_val_mse=best,estimated_fit_flops=flops,best_fit_flops=bf,validation_flops=valops,optimizer_steps=steps,forward_flops_per_example=ff)
    for key,(sec,ops,ep) in milestones.items():result.update({f'first_{key}_seconds':sec,f'first_{key}_flops':ops,f'first_{key}_epoch':ep})
    atomic_json(out/'summary.json',result);summarize(root);return epoch>=cap

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--hours',type=float,default=4);p.add_argument('--slice-seconds',type=float,default=45);p.add_argument('--epochs',type=int,default=10000);p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto');p.add_argument('--out',type=Path,default=Path('overnight_results'));p.add_argument('--seeds',type=int,nargs='+',default=[91001,91002,91003,91004]);p.add_argument('--conditions',nargs='+',choices=['enriched','natural'],default=['enriched','natural']);p.add_argument('--quick',action='store_true');a=p.parse_args()
    if a.hours<=0 or a.slice_seconds<=0 or a.epochs<1:p.error('positive budget and epoch cap required')
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop);torch.set_num_threads(2);device=choose_device(a.device);root=a.out;root.mkdir(parents=True,exist_ok=True)
    if a.quick:a.seeds=[91001];a.conditions=['enriched'];a.epochs=1
    designs=[('cnn64','cnn',64,.001),('attention64','attention',64,.001),('mlp64','mlp',64,.001),('cnn16_reg','cnn',16,.1),('attention32_reg','attention',32,.1),('mlp32_reg','mlp',32,.1),('quadratic16','quadratic',16,.01),('hybrid_cnn16','hybrid_cnn',16,.1),('hybrid_attention16','hybrid_attention',16,.1)]
    if a.quick:designs=[(n,k,8,wd) for n,k,w,wd in designs]
    manifest=dict(seeds=a.seeds,conditions=a.conditions,designs=designs,batch=128,lr=.001,torch=str(torch.__version__),device=device,platform=platform.platform(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),generator_sha256=hashlib.sha256(Path(__file__).with_name('train_matrix_cnn.py').read_bytes()).hexdigest())
    mp=root/'manifest.json'
    if mp.exists():
        old=json.loads(mp.read_text());canonical=json.loads(json.dumps(manifest));
        for key in ('seeds','conditions','designs','batch','lr','source_sha256','generator_sha256','device'):
            if old.get(key)!=canonical[key]:raise RuntimeError(f'Manifest changed: {key}; use new output directory')
    else:atomic_json(mp,manifest)
    start=time.monotonic();deadline=start+a.hours*3600;datasets={};jobs=[];completed=set();bar=tqdm(total=a.hours*3600,unit='s',dynamic_ncols=True,desc=f'{device} time budget')
    try:
        for condition in a.conditions:
            for seed in a.seeds:
                if STOP or time.monotonic()>=deadline:raise StopRun
                bar.set_postfix_str(f'baselines {condition} {seed}');ds=data(seed,condition);structure=baseline_suite(root,seed,condition,*ds,deadline);datasets[condition,seed]=(*ds,structure)
                for name,kind,w,wd in designs:jobs.append(dict(name=name,model=kind,seed=seed,condition=condition,width=w,batch=128,lr=.001,weight_decay=wd))
                bar.n=min(bar.total,time.monotonic()-start);bar.refresh()
        def prior(cfg):
            p=root/f'{cfg["condition"]}_{cfg["seed"]}_{cfg["name"]}'/'summary.json';return json.loads(p.read_text()).get('seconds',0) if p.exists() else -1
        jobs.sort(key=prior)
        while len(completed)<len(jobs) and not STOP and time.monotonic()<deadline:
            for i,cfg in enumerate(jobs):
                if i in completed:continue
                if STOP or time.monotonic()>=deadline:break
                try:
                    if train_slice(root,cfg,*datasets[cfg['condition'],cfg['seed']],device,deadline,a.epochs,a.slice_seconds,bar,start):completed.add(i)
                except Exception:
                    (root/'errors.log').open('a').write(f'\n{cfg}\n'+traceback.format_exc());completed.add(i);tqdm.write(f'Failed {cfg["name"]}; see errors.log')
    except StopRun:pass
    finally:
        bar.n=min(bar.total,time.monotonic()-start);bar.close();summarize(root);print(f'Outputs: {root.resolve()} (leaderboard.tsv, means.tsv, per-run checkpoints)')
if __name__=='__main__':main()
