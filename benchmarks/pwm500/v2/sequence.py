"""Execute through launch.sh. Outputs and checkpoints live outside the checkout."""
import sys,time,json,zipfile,hashlib,fcntl,argparse,platform
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import numpy as np
import torch,motifteach
from power import PowerPanel
from data import M,C,DIGEST,check_splits
from fit import train,tensor,features,onehot,batches,dump,atomic
from run import save_npz

def scores(z,y):
    z=z-z.mean(0)
    y=y-y.mean(0)
    y=y-y.mean(1,keepdims=True)
    return (z.T@y)/np.sqrt((z*z).sum(0)[:,None]*(y*y).mean(0)+1e-8)

def heads(z,y,seed):
    # Features frozen before either confirmation partition is read.
    n=len(y)
    y=y.astype(float)
    mu=y.mean(0)
    a,b=np.split(z[:n].astype(float),2)
    c,d=np.split(y,2)
    s,t=scores(a,c),scores(b,d)
    shuffled=scores(b,np.random.default_rng([seed,9123]).permutation(d))
    center=z[:n].mean(0)
    scale=z[:n].std(0).clip(.01)
    x=(z-center)/scale
    X=x[:n].astype(float)
    gram=X.T@X/n
    rhs=X.T@(y-mu)/n
    def ridge(h):
        w=np.sqrt(h)
        return w[:,None]*np.linalg.solve(gram*w[:,None]*w[None,:]+np.eye(len(w)),w[:,None]*rhs)
    full=ridge(np.ones(X.shape[1]))
    common=full.mean(1,keepdims=True)
    def gate(u):
        return .01+.99*(.5+.5*np.tanh(((s*u).mean(1)-2)/2))
    for name,h in [('pooled',np.zeros(len(full))),('joint',np.ones(len(full))),
                   ('one',gate(s)),('two',gate(t)),('shuffle',gate(shuffled))]:
        w=full if name=='joint' else (full*0 if name=='pooled' else ridge(h))
        coef=common+w-w.mean(1,keepdims=True)
        yield name,x[n:]@coef.astype('f')+mu,h

def ap(truth,score):
    order=np.argsort(-score)
    end=np.r_[np.diff(score[order])!=0,True]
    tp=truth[order].cumsum()[end]
    return float(np.diff(np.r_[0,tp])@(tp/(np.flatnonzero(end)+1))/truth.sum())

def measure(p,clean,delta,pred,reps,previous):
    test=pred[:len(clean)]
    before,after=np.split(pred[len(clean):],2)
    diff=(after-before).reshape(M,reps,C)
    truth=delta.reshape(M,reps,C).mean(1)
    response=diff.mean(1)
    err=abs(test-clean).ravel()
    weak,strong,null=p.kind==1,p.kind==2,p.kind==0
    mask=abs(truth)>.01
    # Every active motif receives equal weight regardless of its number of contexts.
    hit=((response*np.sign(truth)>=.5*abs(truth))&mask).sum(1)/mask.sum(1).clip(1)
    detected=(hit>=.75)&~null
    false=(abs(response).max(1)>=.5)&null
    last,prior=previous
    out=dict(mse=float(np.mean(err**2)),wild=int((err>3).sum()),cases=len(err),
             p99=float(np.quantile(err,.99)),worst1=float(np.sort(err)[-int(np.ceil(.01*len(err))):].mean()),
             specificity=float((abs(response[null])<.5).mean()),false=int(false.sum()),
             weak_ap=ap(weak[~strong],abs(response[~strong]).max(1)),
             null_power=float(np.mean(response[null]**2)))
    for name,m in [('weak',weak),('strong',strong),*p.groups.items()]:
        out[name+'_sensitivity']=float(hit[m].mean())
        out[name+'_effect_mse']=float(((response[m]-truth[m])**2).mean())
        out[name+'_present_mse']=float(((diff[m]-truth[m,None,:])**2).mean())
        out[name+'_found']=int(detected[m].sum())
    for name,m in p.groups.items():
        out[name+'_total']=int(m.sum())
        active=np.broadcast_to(mask[m,None,:],diff[m].shape)
        errors=(diff[m]-truth[m,None,:])[active]
        out[name+'_active_mse']=float(np.mean(errors**2))
        out[name+'_wild_rate']=float(np.mean(abs(errors)>3))
    rs=p.groups['rare_strong']
    if last is not None:
        out['rare_strong_prior']=int((last&rs).sum())
        out['rare_strong_kept']=int((last&rs&detected).sum())
    for name,now,old in [('true',detected,last),('false',false,prior)]:
        if old is not None:
            out[name+'_prior']=int(old.sum())
            out[name+'_kept']=int((old&now).sum())
            out[name+'_lost']=int((old&~now).sum())
            out[name+'_gained']=int((~old&now).sum())
    if not np.isfinite(pred).all(): raise FloatingPointError('nonfinite predictions')
    return out,(detected,false),diff

def run_job(root,p,cfg,n,perm,method,device):
    path=root/f'{p.seed}_{n}_{perm}_{method}'
    path.mkdir(exist_ok=True)
    f=tensor(p.filters,device)
    start=time.monotonic()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    counts=np.zeros(M,dtype=int)
    x,_,y=p.sample(n,1,'base',counts)
    v,_,vy=p.sample(cfg['val'],2,'base')
    test,clean,_=p.sample(cfg['test'],3,'base')
    pre,post,delta=p.probes(cfg['reps'],'base')
    check_splits(x,v,test,pre)
    check_splits(x,v,test,post)
    cut=n//2
    if perm:
        for i,part in enumerate([y[:cut],y[cut:cut+n//4],y[cut+n//4:],vy]):
            p.rng(700+i).shuffle(part,axis=0)
    mu=y[:cut].mean(0)
    sd=y[:cut].std(0).clip(1e-4)
    inputs=np.concatenate([x[cut:],test,pre,post])
    bs=cfg['batch']
    @torch.no_grad()
    def snapshot(model,b,epoch):
        acts=[]; preds=[]
        for chunk in batches(inputs,bs):
            pred,z,_=model(onehot(tensor(chunk,device)),b)
            acts.append(z.cpu().numpy()); preds.append(pred.cpu().numpy())
        save_npz(path/f'e{epoch}.npz',z=np.vstack(acts),native=np.vstack(preds)[cut:]*sd+mu)
    if method=='C':
        z=features(inputs,f,bs).cpu().numpy()
        save_npz(path/'e0.npz',z=z)
        info={'method':'fixed scanner'}
        times=[0]
    else:
        _,_,info=train(path,method,cfg,x[:cut],(y[:cut]-mu)/sd,v,(vy-mu)/sd,
                       f,p.seed,'late',False,snapshot)
        times=[cfg['epochs']//2,cfg['epochs']]
    rows=[]
    first=None
    memory={}
    for epoch in times:
        with np.load(path/f'e{epoch}.npz') as saved:
            z=saved['z']
            native=saved['native'] if method!='C' else None
        def record(arm,pred,h):
            prior=memory.get(arm.removeprefix('time_'),(None,None))
            row,state,diff=measure(p,clean,delta,pred,cfg['reps'],prior)
            average=diff.mean(1)
            active=p.weights!=0
            signed=average*np.sign(p.weights)
            hit=((signed>=.5*abs(p.weights))&active).sum(1)/active.sum(1).clip(1)
            for lo,hi in [(0,0),(1,2),(3,9),(10,49),(50,n*16)]:
                for effect,group in [('strong',2),('weak',1),('null',0)]:
                    ids=(counts>=lo)&(counts<=hi)&(p.kind==group)
                    key=f'{effect}_{lo}_'
                    row[key+'total']=int(ids.sum())
                    if group:
                        row[key+'sensitivity']=float(hit[ids].mean()) if ids.any() else None
                    else:
                        row[key+'specificity']=float((abs(average[ids])<.5).mean()) if ids.any() else None
            if epoch==times[0]: memory[arm]=state
            rows.append(dict(seed=p.seed,n=n,perm=perm,method=method,epoch=epoch,arm=arm,**row))
            save_npz(path/f'raw_{epoch}_{arm}.npz',test=pred[:len(test)].astype('f'),
                     diff=diff.astype('f'),permission=h)
        if native is not None: record('native',native,np.empty(0))
        for arm,pred,h in heads(z,y[cut:],p.seed):
            record(arm,pred,h)
        if first is not None:
            for arm,pred,h in heads(np.column_stack((first,z)),y[cut:],p.seed):
                record('time_'+arm,pred,h)
        else: first=z
    save_npz(path/'truth.npz',clean=clean,delta=delta,counts=counts,y=y,vy=vy)
    p.save(path/'panel.npz')
    save_npz(path/'exposure.npz',counts=counts,**p.groups)
    dump(path/'training.json',dict(info=info,elapsed=time.monotonic()-start,
         peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None))
    dump(path/'rows.json',rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','long'])
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--mode',choices=['independent','aligned','opposed'],default='independent')
    args=parser.parse_args()
    smoke=args.stage=='smoke'
    long=args.stage=='long'
    cfg=dict(batch=8 if smoke else 32,epochs=2 if smoke else 32 if long else 12,
             val=32 if smoke else 1024,test=64 if smoke else 16384 if long else 4096,
             reps=1 if smoke else 32 if long else 8)
    sizes=[64] if smoke else [4096,16384] if long else [4096]
    seeds=range(67001,67001+(8 if long else 1 if smoke else 2))
    methods='ACEI'
    grid=[(s,n,k,m) for s in seeds for n in sizes for k in (0,1) for m in methods]
    root=args.out/args.mode/args.stage
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    device=torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    files=[HERE/'power.py',HERE/'sequence.py',HERE/'launch.sh']+[HERE.parent/f for f in ('data.py','fit.py','run.py','models.py','metrics.py')]
    config=dict(mode=args.mode,cfg=cfg,grid=grid,source=DIGEST,torch=str(torch.__version__),numpy=np.__version__,
        python=platform.python_version(),device=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
        teacher=motifteach.__version__,files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    manifest=root/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(config)):
        raise ValueError('New configuration requires a new --out')
    dump(manifest,config)
    todo=[j for j in grid if not (root/'_'.join(map(str,j))/'rows.json').exists()]
    print('Remaining',len(todo),'of',len(grid),config['device'],cfg,flush=True)
    start=time.monotonic()
    panel=None
    for i,(seed,n,k,m) in enumerate(todo,1):
        if panel is None or panel.seed!=seed: panel=PowerPanel(args.source,seed,args.mode)
        print('Starting',seed,n,k,m,flush=True)
        run_job(root,panel,cfg,n,k,m,device)
        elapsed=time.monotonic()-start
        print(f'{len(grid)-len(todo)+i}/{len(grid)} elapsed {elapsed:.0f}s ETA {elapsed*(len(todo)-i)/i:.0f}s',flush=True)
    for full in [False,True]:
        dest=root/('raw.zip' if full else 'compact.zip')
        with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in files: z.write(f,'source/'+str(f.relative_to(HERE.parent)))
            z.write(manifest,'config.json')
            for job in grid:
                folder=root/'_'.join(map(str,job))
                for f in sorted(folder.iterdir()):
                    if f.suffix=='.json' or f.name in ('panel.npz','exposure.npz') or (full and f.suffix=='.npz'):
                        z.write(f,str(f.relative_to(root)))
        dest.with_suffix('.tmp').replace(dest)
        print(dest,flush=True)
if __name__=='__main__': main()
