import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, argparse, time, json, pathlib, csv, zipfile, concurrent.futures as cf
T=torch
T.set_num_threads(1)
T.set_default_dtype(T.float64)
def trial(seed,p,n,ratio,perm):
    rng=np.random.default_rng(np.random.SeedSequence([seed,p,n,ratio,perm]))
    # Independent rows; correlated candidate families, unknown directions within each family.
    d=4; k=p//d; m=3*n+1024
    z=rng.normal(size=(m,k,d)); common=rng.normal(size=(m,k,1)); z=.8*z+.6*common
    root=rng.normal(size=(m,1)); u=rng.normal(size=(3,d)); u/=np.linalg.norm(u,axis=1,keepdims=True)
    ids=rng.choice(k,3,replace=False); signs=np.array([1.,-1.,1.]);
    x=T.tensor(z); r=T.tensor(root); clean=r[:,0]*ratio*.3+T.tensor(np.tanh(np.einsum('nkd,kd->nk',z[:,ids],u))@signs)*.3
    y=clean+T.tensor(rng.normal(0,.3,m));
    if perm: y[:3*n]=y[:3*n][T.tensor(rng.permutation(3*n))]
    # Known anchor, estimated independently on each block. No test labels used.
    def residual(a,b): return b-a[:,0]*(a[:,0]@b)/(a[:,0]@a[:,0])
    a=slice(0,n); b=slice(n,2*n); c=slice(2*n,3*n); e=slice(3*n,None)
    v=T.einsum('nkd,n->kd',x[a],residual(r[a],y[a])); v=v/(v.norm(dim=1,keepdim=True)+1e-12)
    # Smooth fragmentation: one learned direction per family; no discrete selection.
    for _ in range(8):
        v=v.requires_grad_(); h=T.tanh(T.einsum('nkd,kd->nk',x[a],v)); h=h-r[a]@(r[a].T@h)/(r[a].T@r[a]); score=(h.T@residual(r[a],y[a])).square().sum()/n**2
        g,=T.autograd.grad(score,v,create_graph=True); v=v+.5*g; v=v/(v.norm(dim=1,keepdim=True)+1e-12)
    h=T.tanh(T.einsum('nkd,kd->nk',x,v)).detach(); raw=x.flatten(1)
    rows=[]
    def fit(name,H,gate,train):
        start=time.perf_counter(); A=T.cat((r,H*gate),1); aa=A[train]; yy=y[train]; lam=.3**2/.3**2
        # Anchor unpenalised. Dual ridge after projecting out anchor.
        rr=r[train]; hh=aa[:,1:]; hh=hh-rr@(rr.T@hh)/(rr.T@rr); yy0=residual(rr,yy)
        if hh.shape[1]>len(yy): w=hh.T@T.linalg.solve(hh@hh.T+lam*T.eye(len(yy)),yy0)
        else: w=T.linalg.solve(hh.T@hh+lam*T.eye(hh.shape[1]),hh.T@yy0)
        anchor=(rr[:,0]@(yy-aa[:,1:]@w))/(rr[:,0]@rr[:,0]); pred=A[e,1:]@w+r[e,0]*anchor
        # Independent intervention: replace one family, retaining the others.
        weights=(w*gate).reshape(k,-1); zz=x[e]; alt=T.tensor(rng_alt); true=T.zeros((len(zz),k)); true[:,ids]=.3*T.tensor((np.tanh(np.einsum('nkd,kd->nk',z[e,ids],u))-np.tanh(np.einsum('nkd,kd->nk',rng_alt[:,ids],u)))*signs)
        if H.shape[1]==p: resp=((zz-alt)*weights).sum(-1)
        else: resp=(T.tanh(T.einsum('nkd,kd->nk',zz,v.detach()))-T.tanh(T.einsum('nkd,kd->nk',alt,v.detach())))*weights[:,0]
        err=(resp-true).square().mean(0); energy=true.square().mean(0); mask=energy>0
        rows.append(dict(seed=seed,p=p,n=n,ratio=ratio,perm=perm,method=name,mse=float((pred-clean[e]).square().mean()),net=float(1-err.sum()/energy.sum()),recovered=int((err[mask]<.5*energy[mask]).sum()),decoy=float(err[~mask].mean()),seconds=time.perf_counter()-start))
    rng_alt=rng.normal(size=(1024,k,d))*.8+rng.normal(size=(1024,k,1))*.6
    def gate(H,sl):
        q=H[sl]; rr=r[sl]; q=q-rr@(rr.T@q)/(rr.T@rr); yy=residual(rr,y[sl]); norm=q.square().sum(0).sqrt().clamp_min(1e-12); s=(q.T@yy)/norm; noise=yy.square().mean().sqrt().clamp_min(.3); return T.sigmoid((s.square()/noise.square()-2*np.log(H.shape[1]))/2)
    fit('raw_ridge',raw,T.ones(p),slice(0,3*n)); fit('learned_ridge',h,T.ones(k),slice(0,3*n)); fit('same_evidence',h,gate(h,a),slice(0,3*n)); fit('independent_evidence',h,gate(h,b),slice(0,3*n)); fit('independent_strict',h,gate(h,b),c)
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--seeds',type=int,default=12); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--out',default='large_results'); args=ap.parse_args(); out=pathlib.Path(args.out); out.mkdir(exist_ok=True)
    jobs=[(s,p,n,r,q) for s in range(15001,15001+(1 if args.smoke else args.seeds)) for p in ([32] if args.smoke else [32,128,512,2048]) for n in ([128] if args.smoke else [128,512,1024]) for r in ([120] if args.smoke else [120,400,1000]) for q in [0,1]]
    config=dict(jobs=jobs,torch=T.__version__,numpy=np.__version__); config=json.loads(json.dumps(config)); f=out/'config.json'
    if f.exists() and json.loads(f.read_text())!=config: raise RuntimeError('Configuration changed; use a new output directory')
    f.write_text(json.dumps(config)); path=lambda j:out/('_'.join(map(str,j))+'.json'); pending=[j for j in jobs if not path(j).exists()]; start=time.monotonic(); done=len(jobs)-len(pending)
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(trial,*j):j for j in pending}
        for i,future in enumerate(cf.as_completed(futures),1):
            rows=future.result(); assert all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v,(float,int))); dest=path(futures[future]); tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(rows)); tmp.replace(dest); print(f'{done+i}/{len(jobs)} ETA {(time.monotonic()-start)/i*(len(pending)-i):.0f}s',flush=True)
    rows=[row for j in jobs for row in json.loads(path(j).read_text())]; tsv=out/'raw.tsv'
    with tsv.open('w') as f: w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t'); w.writeheader(); w.writerows(rows)
    with zipfile.ZipFile(out/'matrix_large.zip','w',zipfile.ZIP_DEFLATED) as z: 
        for f in (tsv,out/'config.json',pathlib.Path(__file__)): z.write(f,f.name)
    print(out/'matrix_large.zip',flush=True)
if __name__=='__main__': main()
