"""Run from linux.sh, one writer per result directory."""
import argparse,hashlib,os,sys,json,time,zipfile,platform,shutil,fcntl,io,csv
from pathlib import Path
import numpy as np
import torch
import motifteach
from data import Panel,M,C,check_splits,DIGEST
from fit import train,atomic,dump,features,batches,onehot,tensor
from metrics import regression,recovery,orthogonality

HERE=Path(__file__).resolve().parent
METHODS='ABCDEFGHI'

def plan(stage):
    cfg=dict(batch=64,epochs=24,test=200000,val=2048,reps=128)
    if stage=='smoke':
        cfg.update(batch=8,epochs=2,test=96,val=48,reps=1)
        return cfg,[(41000,32,'base',METHODS),(41000,32,'permutation','I'),
                    (41000,32,'affinity','C'),(41000,32,'pairs','C'),
                    (41000,32,'shuffled','E'),(41000,32,'early','I')]
    if stage=='pilot':
        cfg.update(epochs=8,test=8192,reps=16)
        return cfg,[(40999,4096,'base',METHODS)]
    if stage=='main':
        return cfg,[(seed,n,'base',METHODS) for seed in range(41001,41006)
                    for n in (4096,16384,65536)]
    return cfg,[(seed,16384,case,methods) for seed in range(41001,41006)
                for case,methods in [('permutation',METHODS),('affinity',METHODS),
                    ('pairs',METHODS),('early','EFHI'),('shuffled','EHI')]]

def save_npz(path,**arrays):
    def write(p):
        with p.open('wb') as f:np.savez_compressed(f,**arrays)
    atomic(path,write)

def array_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def generate(p,cfg,n,case,f):
    # Full training budgets are multiples of the generator block size.
    # Common initial blocks yield exactly nested draws without unused sequences.
    size=n
    p.train_counts=np.zeros(M,np.int64)
    seqs=[]
    for stream,count in [(1,size),(2,cfg['val']),(3,cfg['test'])]:
        x,clean,y=p.sample(count,stream,case,counts=p.train_counts if stream==1 else None)
        if stream==1:x,clean,y=x[:n],clean[:n],y[:n]
        seqs.append((x,clean,y))
    check_splits(*(s[0] for s in seqs))
    before,after,delta=p.probes(cfg['reps'],case)
    if case=='affinity':
        def target(x):
            return np.concatenate([(features(t,f,cfg['batch'])@tensor(p.weights,f.device)).cpu().numpy()
                                   for t in batches(x,2048)])
        changed=[]
        for x,clean,y in seqs:
            z=target(x)
            changed.append((x,z,z+(y-clean)))
        seqs=changed
        delta=target(after)-target(before)
    if case=='permutation':
        for _,_,y in seqs[:2]:p.rng(732+len(y)).shuffle(y,axis=0)
    return seqs,before,after,delta

def evaluate(job,p,cfg,n,case,meth,f,pack):
    (tr,va,te),before,after,delta=pack
    x,clean,y=tr
    mean=y.mean(0); sd=np.maximum(y.std(0),1e-4)
    def unscale(z):return z*sd+mean
    reps=cfg['reps']
    def effects(d):return d.reshape(M,reps,C).mean(1)
    def mechanism(d):
        return recovery(p,effects(delta),effects(d))
    if f.is_cuda:torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    @torch.no_grad()
    def observe(model,b,epoch):
        def forward(a):
            return torch.cat([model(onehot(tensor(t,f.device)),b)[0] for t in batches(a,cfg['batch'])]).cpu().numpy()
        # The diagnostic probes are disjoint from the data used for selection.
        count=min(8,reps)
        select=np.arange(M*reps).reshape(M,reps)[:,:count].ravel()
        d=(forward(after[select])-forward(before[select]))*sd
        truth=delta[select].reshape(M,count,C).mean(1)
        est=d.reshape(M,count,C).mean(1)
        feat=torch.cat([model(onehot(tensor(t,f.device)),b)[1] for t in batches(va[0],cfg['batch'])])
        point=recovery(p,truth,est)
        point.update(orthogonality(feat.cpu().numpy(),b.cpu().numpy()*sd))
        dump(job/f'epoch{epoch}.json',point)
        save_npz(job/f'epoch{epoch}.npz',effect=est,truth=truth)
    predict,b,stats=train(job,meth,cfg,x,(y-mean)/sd,va[0],(va[2]-mean)/sd,f,
                          p.seed,'early' if case=='early' else 'late',case=='shuffled',observe)
    pred=unscale(predict(x)[0])
    noise=y-clean
    stat=dict(stats)
    stat.update(train_mse=float(np.mean((y-pred)**2)),noise_tracking=float(
        ((pred-clean)*noise).sum()/((noise**2).sum()+1e-12)))
    _,z=predict(va[0],True)
    stat.update(orthogonality(z,b*sd))
    chunks=[]
    for i,t in enumerate(batches(te[0],8192)):
        chunks.append(unscale(predict(t)[0]))
        if len(te[0])>=50000 and i%5==0:print('  test',min((i+1)*8192,len(te[0])),'/',len(te[0]),flush=True)
    testpred=np.concatenate(chunks)
    stat.update(regression(testpred,te[2],te[1]))
    d=(predict(after)[0]-predict(before)[0])*sd
    stat.update(mechanism(d))
    stat.update(seed=p.seed,n=n,case=case,method=meth,wall_s=time.perf_counter()-start,
                peak_mb=torch.cuda.max_memory_allocated()/2**20 if f.is_cuda else None,
                train_hash=array_hash(x),test_hash=array_hash(te[0]))
    if not np.isfinite(d).all():raise FloatingPointError('intervention prediction')
    save_npz(job/'raw.npz',test_pred=testpred,delta=d,train_pred=pred)
    dump(job/'metrics.json',stat)

def archive(root,jobs):
    from report import report
    report(root)
    rows=[]
    for key in jobs:
        p=root/key/'metrics.json'
        if p.exists():
            stats=json.loads(p.read_text())
            rows.append({k:v for k,v in stats.items() if k!='history'})
    s=io.StringIO()
    dw=csv.DictWriter(s,fieldnames=sorted(set().union(*(r.keys() for r in rows))),delimiter='\t')
    dw.writeheader();dw.writerows(rows)
    atomic(root/'summary.tsv',lambda p:p.write_text(s.getvalue()))
    def write(p):
        with zipfile.ZipFile(p,'w',allowZip64=True) as z:
            for path in sorted(root.rglob('*')):
                if path.is_file() and path.suffix in ('.tsv','.json','.npz','.py','.md','.sh','.txt'):
                    z.write(path,path.relative_to(root))
    atomic(root/'raw_results.zip',write)
    print('Archive',root/'raw_results.zip',flush=True)
    from report import compact
    compact(root)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','main','controls'])
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--batch',type=int)
    args=parser.parse_args()
    cfg,grid=plan(args.stage)
    if args.batch:cfg['batch']=args.batch
    if args.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable. Check NVIDIA driver and torch build.')
    device=torch.device(args.device)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=sorted(HERE.glob('*.py'))
    config=dict(stage=args.stage,grid=grid,cfg=cfg,source=DIGEST,
        torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
        device=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
        teacher=motifteach.__version__,code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    manifest=root/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(config)):
        raise SystemExit('Different code or settings. Choose a new output directory.')
    dump(manifest,config)
    src=root/'source';src.mkdir(exist_ok=True)
    for file in files+[HERE/'linux.sh',HERE/'README.md',HERE/'PROTOCOL.md']:
        if file.exists():shutil.copy2(file,src/file.name)
    keys=[f'{s}_{n}_{case}/{m}' for s,n,case,methods in grid for m in methods]
    done=sum((root/k/'metrics.json').exists() for k in keys)
    print('Starting',done,'/',len(keys),config['device'],cfg,root,flush=True)
    start=time.perf_counter();initial=done
    for seed,n,case,methods in grid:
        folder=root/f'{seed}_{n}_{case}'
        if all((folder/m/'metrics.json').exists() for m in methods):continue
        folder.mkdir(exist_ok=True)
        p=Panel(args.source,seed)
        f=tensor(p.filters,device)
        print('Generating',folder.name,flush=True)
        pack=generate(p,cfg,n,case,f)
        (tr,va,te),_,_,delta=pack
        p.save(folder/'panel.npz')
        save_npz(folder/'truth.npz',train_counts=p.train_counts,train_clean=tr[1],train_y=tr[2],val_clean=va[1],
                 val_y=va[2],test_clean=te[1],test_y=te[2],delta=delta)
        for meth in methods:
            job=folder/meth
            if (job/'metrics.json').exists():continue
            job.mkdir(exist_ok=True)
            print(f'[{done+1}/{len(keys)}] {folder.name} {meth}',flush=True)
            evaluate(job,p,cfg,n,case,meth,f,pack)
            done+=1
            elapsed=time.perf_counter()-start
            eta=elapsed*(len(keys)-done)/(done-initial)
            print(f'{done}/{len(keys)} complete | elapsed {elapsed:.0f}s | rough ETA {eta:.0f}s',flush=True)
            (job/'checkpoint.pt').unlink(missing_ok=True)
        del pack
    archive(root,keys)
    print(f'Completed {done}/{len(keys)}',flush=True)

if __name__=='__main__':main()
