"""Long CPU experiment. Run from the scores directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, fcntl, hashlib, json, platform, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from score import fit

TIMES=(10,20,40,80,120,200,400,800,1600,3200)
BETA=np.array([4,-4,3,-3,2,-2,1,-1])
E=np.array([1,-1,-1,1,0,0,0,0])
TRUTH=np.outer(E,np.arange(6)==0).ravel()
POS=TRUTH!=0

def ap(truth,score):
    order=np.argsort(-score)
    ends=np.r_[score[order][1:]!=score[order][:-1],True]
    tp=truth[order].cumsum()[ends]
    return np.diff(np.r_[0,tp])@(tp/(np.flatnonzero(ends)+1))/truth.sum()

def classify(delta):
    direction=np.sign(delta.mean(1))
    consistency=(delta*direction[:,None]>=.5).mean(1)
    calls=direction*(consistency>=.75)
    return calls, (calls==TRUTH)&POS, (calls!=0)&~POS

def measure(delta):
    calls,true,false=classify(delta)
    signed=delta[POS]*TRUTH[POS,None]
    out=dict(ap=ap(POS,abs(delta.mean(1))),true=true.sum(),false=false.sum(),
             wrong=(signed<=-.5).mean(),rare_mse=((signed-1)**2).mean(),
             null_mse=(delta[~POS]**2).mean())
    for c in (.25,.5,.75):
        out['sens'+str(c)]=(signed>=c).mean()
        out['spec'+str(c)]=(abs(delta[~POS])<c).mean()
    return out,true,false

def transitions(before,after):
    out={}
    for name,mask,old,new in zip(('true','false'),(POS,~POS),before,after):
        for action,risk,events in [('gain',mask&~old,new),('loss',old,~new)]:
            key=name+'_'+action
            out[key]=(risk&events).sum()
            out[key+'_risk']=risk.sum()
    return out

def evaluate(seed,n,perm,smoke):
    rng,shuffle,init,probe=[np.random.default_rng(s) for s in
        np.random.SeedSequence([seed,n]).spawn(4)]
    def x(g,v,d):
        return np.c_[np.eye(8)[g],np.eye(64)[8*g+v],d]
    def sample(m,novel=False):
        g=rng.integers(8,size=m)
        v=np.full(m,7) if novel else rng.integers(7,size=m)
        return x(g,v,.2*rng.normal(size=(m,48))),BETA[g]+E[g]*(v==0)
    a,y=sample(n)
    b,h=sample(256)
    y=y+rng.normal(size=n)
    h=h+rng.normal(size=256)
    if perm:
        y,h=shuffle.permutation(y),shuffle.permutation(h)
    test,target=sample(512 if smoke else 8192)
    novel,unseen=sample(256 if smoke else 4096,True)
    m=32 if smoke else 256
    def panel():
        g=np.repeat(np.arange(8),m)
        z=.2*probe.normal(size=(len(g),48))
        return np.vstack([x(g,i,z) for i in range(7)])
    post,pre=panel(),panel()
    X=np.vstack([a,b,test,novel,post])
    W=init.normal(size=(120,24))*.22
    u=init.normal(size=24)*.15
    history={}
    previous={}
    best=np.inf
    reference=None
    times=(10,40,200,800) if smoke else TIMES
    train_s=0
    start=time.perf_counter()
    for t in range(1,times[-1]+1):
        z=np.tanh(a@W)
        e=(z@u-y)/n
        W-=.08*a.T@((e[:,None]*u)*(1-z*z))
        u-=.08*z.T@e
        if t not in times: continue
        train_s+=time.perf_counter()-start
        tick=time.perf_counter()
        history[t]=W.copy()
        keys=list(history)
        if len(keys)>4:
            keys=[10,40,200,t] if t>200 else [10,40,80,t]
        Z=np.tanh(X@np.hstack([history[k] for k in keys]))
        A,V=Z[:n],Z[n:n+256]
        encode_s=time.perf_counter()-tick
        def contrasts(q):
            q=q.reshape(7,8,m)
            return (q[:6]-q[6]).transpose(1,0,2).reshape(48,m)
        for method in ('current','selected','uniform','global','feature'):
            tick=time.perf_counter()
            if method=='selected':
                loss,lam,chosen,pred=checkpoint
                weights={chosen:1.}
            else:
                s=slice(-24,None) if method=='current' else slice(None)
                mode=method if len(keys)>1 else 'fixed'
                loss,w,lam,p=fit(A[:,s],V[:,s],y,h,mode)
                pred=Z[n+256:,s]@w
                weights=dict(zip(keys[-len(p):],p))
                if method=='current' and loss<best:
                    best=loss
                    checkpoint=(loss,lam,t,pred)
                if method=='current' and t==200:
                    reference=classify(contrasts(np.tanh(pre@W)@w))[1]
            fit_s=time.perf_counter()-tick
            if not np.isfinite(pred).all(): raise ValueError((seed,n,perm,t,method))
            pred_test,pred_novel,q=np.split(pred,[len(test),len(test)+len(novel)])
            err=abs(pred_test-target)
            delta=contrasts(q)
            scores,true,false=measure(delta)
            trans=transitions(previous[method],(true,false)) if method in previous else {}
            previous[method]=(true,false)
            retain={} if reference is None else dict(eligible=reference.sum(),kept=(reference&true).sum())
            row=dict(seed=seed,n=n,perm=perm,step=t,method=method,val=loss,lam=lam,
                iid=err@err/len(err),transfer=np.mean((pred_novel-unseen)**2),
                wild=(err>3).sum(),cases=len(err),p99=np.quantile(err,.99),
                worst1=np.sort(err)[-int(np.ceil(.01*len(err))):].mean(),
                train_s=train_s,encode_s=encode_s,fit_s=fit_s,
                **scores,**trans,**retain)
            raw=dict(delta=delta,errors=pred_test-target,novel=pred_novel-unseen,
                     weights=np.array([weights.get(k,0) for k in times]))
            yield row,raw
        start=time.perf_counter()

def job(args):
    path,seed,n,smoke=args
    rows=[]
    arrays={}
    for perm in (0,1):
        for row,raw in evaluate(seed,n,perm,smoke):
            rows.append(row)
            for k,v in raw.items(): arrays.setdefault(k,[]).append(v)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,rows=json.dumps(rows,default=int,allow_nan=False),**arrays)
    tmp.replace(path)
    return path.name

def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[-1]),delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)

def finish(root,paths):
    rows=[]
    groups={}
    feature_path=root/'features.tsv'
    with feature_path.open('w') as stream:
        stream.write('seed\tn\tperm\tstep\tmethod\tfamily\tvariant\ttruth\tmean\tpositive_fraction\tnegative_fraction\tcall\n')
        for p in paths:
            with np.load(p) as f:
                for r,d in zip(json.loads(f['rows'].item()),f['delta']):
                    prefix='\t'.join(str(r[k]) for k in ('seed','n','perm','step','method'))
                    values=np.stack([d.mean(1),(d>=.5).mean(1),(d<=-.5).mean(1),classify(d)[0]],1)
                    for j,(avg,pos,neg,call) in enumerate(values):
                        stream.write(f'{prefix}\t{j//6}\t{j%6}\t{TRUTH[j]}\t{avg:.9g}\t{pos}\t{neg}\t{call}\n')
    for p in paths:
        with np.load(p) as f:
            part=json.loads(f['rows'].item())
        rows.extend(part)
        for r in part:
            k=tuple(r[a] for a in ('n','perm','step','method'))
            groups.setdefault(k,[]).append(r)
    write(root/'raw.tsv',rows)
    summary=[]
    for key,part in groups.items():
        r=dict(zip(('n','perm','step','method'),key),seeds=len(part))
        for field in sorted(part[0].keys()-r.keys()-{'seed'}):
            v=np.array([x[field] for x in part])
            r[field]=v.mean()
            r[field+'_se']=v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else ''
        for num,den in [('wild','cases'),('kept','eligible')]+[(k[:-5],k) for k in part[0] if k.endswith('_risk')]:
            if den in part[0]:
                total=sum(x[den] for x in part)
                r[num+'_rate']=sum(x[num] for x in part)/total if total else ''
        summary.append(r)
    write(root/'summary.tsv',summary)
    with zipfile.ZipFile(root/'results.tmp','w') as z:
        for p in paths+[feature_path,root/'raw.tsv',root/'summary.tsv',root/'config.json',Path(__file__),Path(__file__).with_name('score.py')]:
            z.write(p,p.name)
    (root/'results.tmp').replace(root/'results.zip')
    print('Completed',len(rows),'rows',root/'results.zip',flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seeds',type=int,default=128)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    root=a.out.expanduser().resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(smoke=a.smoke,seeds=1 if a.smoke else a.seeds,numpy=np.__version__,
                python=platform.python_version(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__),Path(__file__).with_name('score.py'))})
    cfg=root/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config: raise ValueError('Configuration changed. Choose another --out')
    cfg.write_text(json.dumps(config))
    tasks=[(root/f'{seed}_{n}.npz',seed,n,a.smoke) for seed in range(64001,64001+config['seeds'])
           for n in ([128] if a.smoke else [128,256,1024])]
    pending=[x for x in tasks if not x[0].exists()]
    done=len(tasks)-len(pending)
    print(f'Resuming {done}/{len(tasks)}, workers {a.workers}',flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,x) for x in pending]),1):
            name=f.result()
            elapsed=time.monotonic()-start
            print(f'{done+i}/{len(tasks)} {name} elapsed {elapsed:.0f}s ETA {elapsed*(len(pending)-i)/i:.0f}s',flush=True)
    finish(root,[x[0] for x in tasks])

if __name__=='__main__': main()
