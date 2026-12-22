"""Paired linear exceptions. Run through combined.sh."""
from curves import (np,ap,Path,csv,json,hashlib,zipfile,fcntl,time,argparse,
                    ProcessPoolExecutor,as_completed,platform)
import os
SIZES=(128,256,512,1024,2048,4096)
CASES=('easy','weak','mask120')
RARE=np.array([19,23,27,31])

def data(seed,case):
    rng=np.random.default_rng(seed)
    p=.5/np.arange(1,33)**.8
    general=np.linspace(3,1,16)
    if case=='mask120': general[0]=120.
    amp={'easy':1.5,'weak':.5,'mask120':1.}[case]
    beta=np.zeros(32)
    beta[RARE]=amp*(np.ones(4) if case=='easy' else np.array([1,-1,1,-1]))
    d=256 if case=='mask120' else 0
    proxy=rng.integers(32,size=d)
    def draw(n):
        x=(rng.random((n,32))<p).astype(float)
        g=x[:,::2]+x[:,1::2]
        q=(x[:,1::2]-x[:,::2])/2
        if d:
            noise=rng.random((n,d))<p[proxy]
            z=np.where(rng.random((n,d))<.45,x[:,proxy],noise)
            q=np.c_[q,z]
        return g,q,g@general,x@beta,rng.normal(size=n),x
    return draw(2048),draw(2048),draw(8192),np.r_[beta[1::2],np.zeros(d)],amp

def residual(g,q,y):
    # Remove the shared subspace, including rank-deficient early prefixes.
    coeff=np.linalg.lstsq(g,np.column_stack((q,y)),rcond=None)[0]
    return q-g@coeff[:,:-1],y-g@coeff[:,-1],coeff

def evidence(q,y):
    return (q.T@y)/np.sqrt((q*q).sum(0)*np.mean(y*y)+1.e-12)

def gate(a,b):
    return .01+.99*(1+np.tanh((a*b-4)/2))/2

def solve(gram,c,h):
    # Solve in rescaled coordinates. A zero permission fixes a coefficient at zero.
    s=np.sqrt(h)
    return s*np.linalg.solve(gram*s[:,None]*s[None,:]+np.eye(len(s)),s*c)

def iterate(gram,c,h):
    s=np.sqrt(h)
    M=gram*s[:,None]*s[None,:]+np.eye(len(h))
    I=np.eye(len(h))
    B=I/np.trace(M)
    for _ in range(18):
        B=B@(2*I-M@B)
    return s*(B@(s*c))

def experiment(seed,case):
    left,right,test,target,amp=data(seed,case)
    gt,qt,base,extra,_,xt=test
    affected=xt[:,RARE].sum(1)>0
    assert affected.any()
    for control in ('signal','null','perm'):
        truth=target if control=='signal' else np.zeros_like(target)
        clean=base+(0 if control=='null' else extra)
        pos=truth!=0
        prior={}
        reference={}
        bank=None
        for n in SIZES:
            tick=time.perf_counter()
            streams=[]
            for i,source in enumerate((left,right)):
                g,q,b,e,noise,x=[v[:n//2] for v in source]
                y=b+noise+(0 if control=='null' else e)
                if control=='perm':
                    y=np.random.default_rng([seed,i,n,7]).permutation(y)
                streams.append((g,q,y,x))
            g,q,y,x=[np.concatenate(z) for z in zip(*streams)]
            l,u,_=residual(*streams[0][:3])
            r,v,_=residual(*streams[1][:3])
            a,b=evidence(l,u),evidence(r,v)
            # Shuffle only the confirmation residual, preserving the general signal.
            shuffled=evidence(r,np.random.default_rng([seed,n,9]).permutation(v))
            old=np.linalg.lstsq(streams[0][3],streams[0][2],rcond=None)[0]
            history=np.r_[old[1::2]-old[::2],np.zeros(len(a)-16)]
            Q,Y,C=residual(g,q,y)
            gram,c=Q.T@Q,Q.T@Y
            bank=a if bank is None else .5*(bank+a)
            full_old=solve(l.T@l,l.T@u,np.ones_like(a))
            confirm=abs(b)>2.5
            hist=(abs(history)>.65)&confirm&(history*b>0)
            release=(abs(a)>2.5)&confirm&(a*b>0)
            gates={'pooled':a*0,'joint':np.ones_like(a),'one':gate(a,a),
                   'memory_all':abs(full_old)>.65,'memory':abs(history)>.65,'hard':release,'soft':gate(a,b),'history':hist,
                   'union':hist|release,'temporal':gate(bank,b),
                   'shuffle':gate(a,shuffled),'recursive':gate(a,b),'recurrent':gate(a,b)}
            shared=time.perf_counter()-tick
            for name,h in gates.items():
                tick=time.perf_counter()
                w=iterate(gram,c,h) if name=="recurrent" else solve(gram,c,h)
                if name=='recursive':
                    # Reassess each split conditional on all other current releases.
                    # Each stream updates separately until final confirmation.
                    updated=[]
                    for z,t in ((l,u),(r,v)):
                        s=evidence(z,t)
                        for j in range(2):
                            d=solve(z.T@z,z.T@t,gate(s,s))
                            err=t-z@d
                            norm=np.sum(z*z,0)
                            s=(z.T@err+norm*d)/np.sqrt(norm*np.mean(err**2)+1e-12)
                        updated.append(s)
                    h=gate(*updated)
                    w=solve(gram,c,h)
                general=C[:,-1]-C[:,:-1]@w
                cost=time.perf_counter()-tick
                err=gt@general+qt@w-clean
                if not np.isfinite(err).all(): raise ValueError((case,n,name))
                detected=(abs(w)>=amp/2)
                good=detected&pos&(w*truth>0)
                bad=detected&~pos
                scores=dict(seed=seed,case=case,control=control,n=n,method=name,
                    mse=np.mean(err**2),rare_case_mse=np.mean(err[affected]**2),
                    effect_mse=np.mean((w[RARE//2]-truth[RARE//2])**2),
                    ap=ap(pos,abs(w)) if pos.any() else None,
                    sensitivity=good.sum()/pos.sum() if pos.any() else None,
                    specificity=1-bad.sum()/(~pos).sum(),false=bad.sum(),
                    false_proxy=bad[16:].sum(),wrong=(detected&pos&(w*truth<0)).sum(),
                    wild=(abs(err)>3).sum(),cases=len(err),p99=np.quantile(abs(err),.99),
                    worst1=np.sort(abs(err))[-82:].mean(),shared_s=shared,fit_s=cost)
                for label,state,allowed in [('true',good,pos),('false',bad,~pos)]:
                    old=prior.get((name,label))
                    for event in ('gain','loss'):
                        risk=None if old is None else allowed&(~old if event=='gain' else old)
                        scores[label+'_'+event]=None if old is None else (risk&(state if event=='gain' else ~state)).sum()
                        scores[label+'_'+event+'_risk']=None if old is None else risk.sum()
                    prior[name,label]=state
                if n==256: reference[name]=good
                scores['eligible']=reference[name].sum() if n>=256 else None
                scores['kept']=(reference[name]&good).sum() if n>=256 else None
                yield scores,(w,h,truth,err,general)

def job(task):
    root,seed,case=task
    dest=root/f'{seed}-{case}.npz'
    rows,arrays=zip(*experiment(seed,case))
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,rows=json.dumps(rows,default=int,allow_nan=False),
            **dict(zip(('effects','permissions','truth','errors','general'),map(np.stack,zip(*arrays)))))
    tmp.replace(dest)
    return dest.name

def finish(root,paths):
    groups={}
    with (root/'raw.tsv').open('w') as stream,(root/'features.tsv').open('w') as feat:
        writer=None
        feat.write('seed\tcase\tcontrol\tn\tmethod\tpair\ttruth\teffect\tpermission\n')
        for path in paths:
            with np.load(path) as f:
                rows=json.loads(f['rows'].item())
                effects,truth,h=f['effects'],f['truth'],f['permissions']
            for row,w,b,gate_values in zip(rows,effects,truth,h):
                if writer is None:
                    writer=csv.DictWriter(stream,list(row),delimiter='\t')
                    writer.writeheader()
                writer.writerow(row)
                key=tuple(row[k] for k in ('case','control','n','method'))
                groups.setdefault(key,[]).append(row)
                prefix='\t'.join(map(str,[row['seed'],*key]))
                for j in range(16):
                    feat.write(f'{prefix}\t{j}\t{b[j]}\t{w[j]}\t{gate_values[j]}\n')
    with (root/'summary.tsv').open('w') as out:
        out.write('case\tcontrol\tn\tmethod\tmetric\tseeds\tmean\tse\tdelta_vs_joint\tpaired_se\n')
        for key,rows in groups.items():
            base=groups[key[:3]+('joint',)]
            assert [r['seed'] for r in rows]==[r['seed'] for r in base]
            for metric in list(rows[0])[5:]+['wild_rate','retention','true_gain_rate','true_loss_rate','false_gain_rate','false_loss_rate']:
                def values(group):
                    if metric in group[0]: return [r[metric] for r in group]
                    num,den={'retention':('kept','eligible'),'wild_rate':('wild','cases')}.get(metric,(metric[:-5],metric[:-5]+'_risk'))
                    return [r[num]/r[den] if r[den] else None for r in group]
                x,y=values(rows),values(base)
                a=np.array([i for i in x if i is not None])
                diff=np.array([i-j for i,j in zip(x,y) if i is not None and j is not None])
                def stats(v):
                    return [v.mean() if len(v) else '',v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else '']
                out.write('\t'.join(map(str,[*key,metric,len(a),*stats(a),*stats(diff)]))+'\n')
    files=[root/name for name in ('raw.tsv','features.tsv','summary.tsv','config.json')]
    files+=[Path(__file__).with_name(name) for name in ('shoulders.py','score.py','curves.py','combined.sh')]
    for name in ('compact','results'):
        tmp=root/(name+'.tmp')
        with zipfile.ZipFile(tmp,'w') as z:
            for p in files: z.write(p,p.name,compress_type=zipfile.ZIP_DEFLATED)
            if name=='results':
                for p in paths: z.write(p,p.name)
        tmp.replace(root/(name+'.zip'))
    print('Completed',root/'results.zip',flush=True)

def check():
    r=np.random.default_rng(9)
    x=r.normal(size=(128,16))
    q=r.normal(size=(128,9))
    z,y,C=residual(x,q,x[:,0]*120+q[:,2])
    assert np.max(abs(x.T@z))<1e-9
    assert np.allclose(y,z[:,2])
    h=gate(np.ones(9),np.ones(9))
    assert np.allclose(iterate(z.T@z,z.T@y,h),solve(z.T@z,z.T@y,h))
    a=list(experiment(65999,'weak'))
    for (row,b),(_,c) in zip(a,experiment(65999,'weak')):
        for i,j in zip(b,c): np.testing.assert_allclose(i,j)
        if row['method']=='pooled': assert np.all(b[0]==0)
        if row['control']=='null': assert not b[2].any()
    print('Projection, recurrent readout, controls and replay passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',default=128,type=int)
    p.add_argument('--workers',default=8,type=int)
    args=p.parse_args()
    check()
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=dict(seeds=args.seeds,python=platform.python_version(),numpy=np.__version__,
             code={k:hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                   for k in ('shoulders.py','curves.py','score.py')})
    f=root/'config.json'
    if f.exists() and json.loads(f.read_text())!=cfg: raise ValueError('Changed configuration: use a new output directory')
    f.write_text(json.dumps(cfg))
    jobs=[(root,s,c) for s in range(65001,65001+args.seeds) for c in CASES]
    paths=[root/f'{s}-{c}.npz' for _,s,c in jobs]
    pending=[j for j,p in zip(jobs,paths) if not p.exists()]
    done=len(paths)-len(pending)
    print(f'Resuming shoulders {done}/{len(paths)}',flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,j) for j in pending]),1):
            name=f.result()
            elapsed=time.monotonic()-start
            print(f'{done+i}/{len(paths)} {name} elapsed {elapsed:.0f}s ETA {elapsed*(len(pending)-i)/i:.0f}s',flush=True)
    finish(root,paths)
