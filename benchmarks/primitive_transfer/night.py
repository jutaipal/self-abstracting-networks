#!/usr/bin/env python3
"""Time-budgeted paired follow-up. CPU methods plus optional PyTorch controls.
Completed rows are saved atomically; interrupted neural fits report best checkpoint
and are rerun from seed on resume rather than silently resumed with a new budget.
"""
import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import argparse,csv,hashlib,json,math,signal,time,copy
from pathlib import Path
import numpy as np
from benchmark import generate,fit_methods,evaluate,aggregate,write_rows,choose
STOP=False
def signal_stop(*_):
    global STOP
    STOP=True

def neural(D,base,kind,device,seconds,epochs,deadline,history,tick,width=64):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.manual_seed(D.seed+1000*D.replica)
    if device=='cuda':torch.cuda.manual_seed_all(D.seed+1000*D.replica)
    torch.set_num_threads(2)
    d=len(D.p);p=D.train_x.mean(0);q=D.source_y.shape[1]
    class MLP(nn.Module):
        def __init__(self,out=1,skip=True,zero=False):
            super().__init__();self.encoder=nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Dropout(.10))
            self.head=nn.Linear(width,out);self.skip=nn.Linear(d,out) if skip else None
            if zero:
                nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
                if self.skip is not None:nn.init.zeros_(self.skip.weight);nn.init.zeros_(self.skip.bias)
        def forward(self,x):
            y=self.head(self.encoder(x))
            if self.skip is not None:y=y+self.skip(x)
            return y
    class CNN(nn.Module):
        def __init__(self):
            super().__init__();c=32;self.net=nn.Sequential(nn.Conv1d(1,c,5,padding=2),nn.GELU(),nn.Conv1d(c,c,3,padding=1),nn.GELU())
            self.head=nn.Sequential(nn.Flatten(),nn.Linear(c*d,width),nn.GELU(),nn.Dropout(.1),nn.Linear(width,1));self.skip=nn.Linear(d,1)
        def forward(self,x):return self.head(self.net(x[:,None,:]))+self.skip(x)
    class Attention(nn.Module):
        def __init__(self):
            super().__init__();c=32;self.pos=nn.Parameter(torch.randn(1,d,c)*.02);self.inp=nn.Linear(1,c)
            self.att=nn.MultiheadAttention(c,4,batch_first=True);self.norm=nn.LayerNorm(c);self.ff=nn.Sequential(nn.Linear(c,c*2),nn.GELU(),nn.Linear(c*2,c))
            self.head=nn.Sequential(nn.Flatten(),nn.Linear(c*d,width),nn.GELU(),nn.Dropout(.1),nn.Linear(width,1));self.skip=nn.Linear(d,1)
        def forward(self,x):
            z=self.inp(x[:,:,None])+self.pos;u=self.norm(z);z=z+self.att(u,u,u,need_weights=False)[0];z=z+self.ff(z)
            return self.head(z)+self.skip(x)
    def forward_ops(name,out=1):
        # Approximate multiply/add counts for dense/conv/attention forward; excludes pointwise, optimiser and memory traffic.
        if name=='cnn':return 2*(d*32*5+d*32*32*3+32*d*width+width+d)
        if name=='attention':return 2*(d*32+4*d*32*32+2*d*d*32+4*d*32*32+32*d*width+width+d)
        return 2*(d*width+width*width+(width+d)*out)
    def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    X=tensor(D.train_x-p);V=tensor(D.val_x-p)
    # A guarded residual cannot alter the fitted shared representation; epoch zero is a legitimate option.
    guarded=kind=='guarded_nn'
    y=tensor(D.train_y-(base.predict(D.train_x) if guarded else 0)).reshape(-1,1)
    vy=tensor(D.val_y-(base.predict(D.val_x) if guarded else 0)).reshape(-1,1)
    start=time.monotonic();end=min(deadline,start+seconds)
    fitops=base.ops if guarded else 0;pre_epochs=0;steps=0
    hist=[];rng=np.random.default_rng(D.seed+700*D.replica)
    def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    def train_phase(m,x,y,v,vy,end_phase,phase,maxep,fo,include_zero):
        nonlocal fitops,steps
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.03)
        best=float('inf');bs=None;be=0;bf=fitops;bt=time.monotonic()-start
        def assess(ep):
            nonlocal best,bs,be,bf,bt
            m.eval()
            with torch.no_grad():loss=float(F.mse_loss(m(v),vy).cpu())
            if not math.isfinite(loss):raise FloatingPointError('nonfinite validation loss')
            if loss<best:best=loss;bs=state(m);be=ep;bf=fitops;bt=time.monotonic()-start
            return loss
        if include_zero:assess(0)
        for ep in range(1,maxep+1):
            if STOP or time.monotonic()>=end_phase:break
            m.train();losses=[];seen=0
            for ix in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/128))):
                if STOP or time.monotonic()>=end_phase:break
                index=torch.as_tensor(ix,dtype=torch.long,device=device)
                opt.zero_grad(set_to_none=True);loss=F.mse_loss(m(x[index]),y[index]);loss.backward();opt.step()
                val=float(loss.detach().cpu())
                if not math.isfinite(val):raise FloatingPointError('nonfinite training loss')
                losses.append(val*len(ix));seen+=len(ix);steps+=1;fitops+=int(3*fo*len(ix))
            if seen==0:break
            vl=assess(ep)
            hist.append(dict(phase=phase,epoch=ep,train_mse=sum(losses)/seen,val_mse=vl,estimated_fit_ops=fitops,seconds=time.monotonic()-start,optimizer_steps=steps))
            # Save progress even when a run is interrupted; per-job histories are not test-based selection.
            if ep%5==0:write_rows(history,hist)
            tick()
        if bs is None:assess(0)
        m.load_state_dict(bs);return m,best,be,bf,bt
    if kind=='source_mlp':
        # Independent source validation. Source representation is then fine-tuned;
        # charged source pretraining is included in target fit cost.
        sm=MLP(q,skip=False).to(device);S=tensor(D.source_x-p);SY=tensor(D.source_y)
        cut=max(1,int(.85*len(S)));se=min(end,start+seconds*.35)
        sm,_,pre_epochs,_,_=train_phase(sm,S[:cut],SY[:cut],S[cut:],SY[cut:],se,'source',max(5,epochs//3),forward_ops('mlp',q),True)
        model=MLP(1).to(device);model.encoder.load_state_dict(sm.encoder.state_dict())
    elif kind=='cnn':model=CNN().to(device)
    elif kind=='attention':model=Attention().to(device)
    else:model=MLP(1,zero=guarded).to(device)
    model,best,ep,bestops,bestsecs=train_phase(model,X,y,V,vy,end,'target',epochs,forward_ops(kind),True)
    write_rows(history,hist or [dict(phase='target',epoch=0,train_mse='',val_mse=best,estimated_fit_ops=fitops,seconds=time.monotonic()-start,optimizer_steps=steps)])
    class Result:
        name=kind;val=best;alpha=.03;edit_count=0;notes={};ops=bestops;time=bestsecs+(base.time if guarded else 0.)
        A=base.A if guarded else None;discrete=base.discrete if guarded else False
        def predict(self,x):
            model.eval();parts=[]
            with torch.no_grad():
                for z in tensor(x-p).split(256):parts.append(model(z).reshape(-1).cpu().numpy())
            out=np.concatenate(parts)
            return out+base.predict(x) if guarded else out
        def complexity(self):
            n=sum(z.numel() for z in model.parameters())
            if guarded:
                c,l,w=base.complexity()
                # If best epoch is zero, the residual network adds no learned
                # computation; count it separately as allocated capacity below.
                return (c if ep==0 else c+n,l,w)
            return n,0,0
    obj=Result()
    result=evaluate(D,obj)
    result.update(best_epoch=ep,source_best_epoch=pre_epochs,total_epochs=sum(h['phase']=='target' for h in hist),
                  total_fit_ops_estimate=fitops,optimizer_steps=steps,total_fit_seconds=time.monotonic()-start+(base.time if guarded else 0.),
                  allocated_nn_parameters=sum(z.numel() for z in model.parameters()),
                  status='partial' if STOP or time.monotonic()>=deadline else 'complete')
    return result

def conservative_adaptive(D,models):
    """New, predeclared NIGHT-only rule, not fitted to pilot test results.
    Exclude the high-variance unrestricted private path, compare the remaining
    candidates using paired validation errors and a one-SE simplicity heuristic.
    This is a predictive selection heuristic, not a hypothesis test.
    """
    eligible=('target_linear','target_ridge_raw','target_elastic_raw','continuous_pool',
              'continuous_private','hard_pool','overlap_pool','guarded_private','revised_pool','revised_private')
    losses={k:(models[k].predict(D.val_x)-D.val_y)**2 for k in eligible}
    best=min(eligible,key=lambda k:losses[k].mean());choices=[]
    for k in eligible:
        difference=losses[k]-losses[best]
        if difference.mean()<=difference.std(ddof=1)/np.sqrt(len(difference)):
            c,l,w=models[k].complexity();choices.append((c+w,l,losses[k].mean(),k))
    _,_,_,key=min(choices)
    m=copy.copy(models[key]);m.name='conservative_adaptive';m.notes={'chosen':key}
    m.ops=models['adaptive'].ops
    m.time=models['adaptive'].time
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hours',type=float,default=4.);p.add_argument('--device',default='auto',choices=['auto','cpu','mps','cuda'])
    p.add_argument('--out',type=Path,default=Path('transfer_night_results'));p.add_argument('--first',type=int,default=68301)
    p.add_argument('--seeds',type=int,default=100);p.add_argument('--d',type=int,default=64);p.add_argument('--source-n',type=int,default=3000)
    p.add_argument('--sizes',default='350,900');p.add_argument('--noises',default='1.5,2.5');p.add_argument('--conditions',default='shared,mixed,unrelated')
    p.add_argument('--neural-seconds',type=float,default=25.);p.add_argument('--epochs',type=int,default=350);p.add_argument('--no-neural',action='store_true')
    p.add_argument('--max-blocks',type=int,default=0,help='Optional cap for quick smoke testing')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.hours<=0 or a.neural_seconds<=0: p.error('positive budget required')
    kinds=['mlp','source_mlp','cnn','attention','guarded_nn']
    if not a.no_neural:
        import torch
        dev=a.device
        if dev=='auto':dev='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        if dev=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
        if dev=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS requested but unavailable')
        torch_version=torch.__version__
    else:dev='cpu';torch_version=None;kinds=[]
    try:
        from tqdm import tqdm
    except ImportError:
        class tqdm:
            def __init__(self,total,unit,desc):self.total=total;self.n=0;self.desc=desc;self.post='';self.last=0
            def update(self,n):
                self.n+=n
                if time.monotonic()-self.last>=15:
                    print(f"{self.desc}: {100*self.n/self.total:.1f}% {self.n:.0f}/{self.total:.0f}s {self.post}",flush=True);self.last=time.monotonic()
            def set_postfix_str(self,s):self.post=s
            def close(self):pass
    signal.signal(signal.SIGINT,signal_stop);signal.signal(signal.SIGTERM,signal_stop)
    sizes=[int(x) for x in a.sizes.split(',')];noises=[float(x) for x in a.noises.split(',')];conditions=a.conditions.split(',')
    cfg={k:v for k,v in vars(a).items() if k not in ('hours','out','max_blocks')};cfg.update(actual_device=dev,torch=torch_version,numpy=np.__version__)
    cfg['benchmark_sha256']=hashlib.sha256(Path(__file__).with_name('benchmark.py').read_bytes()).hexdigest()
    cfg['runner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    man=a.out/'manifest.json'
    if man.exists() and json.loads(man.read_text())!=cfg:raise RuntimeError('Existing results use another configuration; use a fresh --out (hours/max-blocks may change)')
    man.write_text(json.dumps(cfg,indent=2)+'\n')
    results=a.out/'runs.tsv';rows=list(csv.DictReader(results.open(),delimiter='\t')) if results.exists() else []
    def save(row):
        key=(row['block'],row['method'])
        rows[:]=[r for r in rows if (r['block'],r['method'])!=key];rows.append(row)
        write_rows(results,rows)
    def present():
        # Separate sampling regimes; means.tsv contains only completed rows.
        groups={}
        for r in rows:
            if r.get('status')!='complete':continue
            key=(str(r['n_train']),str(r['noise']))
            groups.setdefault(key,[]).append(r)
        summaries=[]
        for (n,s),g in groups.items():
            # Remove fields which are not numeric prior to aggregation.
            metrics=[{k:v for k,v in z.items() if k not in ('block','status','n_train','noise')} for z in g]
            for m in aggregate(metrics):summaries.append(dict(n_train=n,noise=s,**m))
        write_rows(a.out/'means.tsv',summaries)
    deadline=time.monotonic()+a.hours*3600;start=time.monotonic()
    bar=tqdm(total=a.hours*3600,unit='s',desc=f'{dev} time budget')
    def tick():bar.update(max(0,min(bar.total,time.monotonic()-start)-bar.n))
    cpu_expected={'target_linear','target_ridge','target_ridge_raw','target_elastic','target_elastic_raw','continuous_pool','continuous_private','hard_pool','overlap_pool','pool_private','guarded_private','revised_pool','revised_private','adaptive','conservative_adaptive'}
    blocks=0
    try:
        for seed in range(a.first,a.first+a.seeds):
            for n in sizes:
                for noise in noises:
                    for cond in conditions:
                        if STOP or time.monotonic()>=deadline or (a.max_blocks and blocks>=a.max_blocks):return
                        block=f'{seed}_{cond}_{n}_{noise:g}'
                        expected=cpu_expected|set(kinds)|({'structure_oracle'} if cond!='unrelated' else set())
                        done={r['method'] for r in rows if r['block']==block and r['status']=='complete'}
                        if expected<=done:continue
                        blocks+=1;bar.set_postfix_str(block+' classical')
                        D=generate(seed,cond,d=a.d,n=n,source_n=a.source_n,nval=max(250,n//2),noise=noise,replica=0)
                        models=fit_methods(D)
                        models['conservative_adaptive']=conservative_adaptive(D,models)
                        for m in models.values():
                            if m.name not in done:
                                row=evaluate(D,m);row.update(block=block,n_train=n,noise=noise,status='complete');save(row)
                        tick();present()
                        # Dynamic guard chosen only by target validation, no test selection.
                        base=choose([models['guarded_private'],models['revised_private']])
                        # Rotate order so the final interrupted block does not always omit the same control.
                        shift=(seed+n)%len(kinds) if kinds else 0
                        for kind in kinds[shift:]+kinds[:shift]:
                            if STOP or time.monotonic()>=deadline:return
                            if kind in done:continue
                            bar.set_postfix_str(block+' '+kind)
                            try:
                                row=neural(D,base,kind,dev,a.neural_seconds,a.epochs,deadline,a.out/'histories'/f'{block}_{kind}.tsv',tick)
                            except (RuntimeError,FloatingPointError) as e:
                                if 'out of memory' not in str(e).lower() and not isinstance(e,FloatingPointError):raise
                                # OOM/nonfinite is explicit and is not silently replaced by stale results.
                                with (a.out/'errors.log').open('a') as f:f.write(f'{block}\t{kind}\t{type(e).__name__}\t{e}\n')
                                continue
                            row.update(block=block,n_train=n,noise=noise);save(row);tick();present()
    finally:
        tick();bar.close();present()
        print(f'Wrote {len(rows)} rows in {time.monotonic()-start:.1f}s to {a.out}; resume with the identical command.')

if __name__=='__main__':main()
