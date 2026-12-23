"""Controlled synthetic decomposition with independent test interventions."""
from pathlib import Path
import argparse,csv,hashlib,json,platform,time,zipfile
import torch
import numpy as np
from matrices import conditional,basis,fragments,permits,support,ancestors

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
K,DEPTH=3,3
M=K*2**DEPTH
A=ancestors(K,DEPTH)
REVERSE=torch.cat([torch.arange(b-1,a-1,-1) for a,b in ((0,3),(3,6),(6,12),(12,24))])
CASES={"shallow":[3,4,5],"mixed":[3,9,22],"deep":[12,17,22],"weak":[12,17,22],"null":[],"perm":[12,17,22]}
ARMS=("merged","all","ridge","raw_gate","orthogonal","path_gate","reverse","dual","dual_joint")


def features(seed):
    streams=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    def draw(r):
        a=torch.from_numpy(r.normal(size=(1024,1+M)))
        roots=.7*a[:,:1]+np.sqrt(1-.7**2)*a[:,1:1+K]
        logits=a[:,1+K:]
        return roots,logits,fragments(roots,logits,DEPTH)[0]
    _,_,x=draw(streams[0])
    roots,z,t=draw(streams[1])
    e=torch.from_numpy(streams[2].normal(size=(1024,1)))*.30
    replacements=torch.from_numpy(streams[3].normal(size=z.shape))
    changed=z[:,None,:]+torch.eye(M-K)[None,:,:]*(replacements-z)[:,None,:]
    after,_=fragments(roots[:,None,:].expand(-1,M-K,-1).reshape(-1,K),changed.reshape(-1,M-K),DEPTH)
    delta=after.reshape(len(t),M-K,M)-t[:,None,:]
    return x,e,t,delta,streams[4]


def ridge(x,y):
    # Conventional training-only GCV, unpenalised roots, in original coordinates.
    grid=10.**torch.arange(-4.,5.)
    eye=torch.eye(M)
    penalties=torch.cat((torch.zeros(K),torch.ones(M-K)))
    gram=x.T@x
    c=torch.linalg.solve(gram+grid[:,None,None]*torch.diag(penalties),eye)
    b=c@(x.T@y)
    residual=y-x@b
    df=(c*gram).sum((1,2))+1
    gcv=residual.square().mean((1,2))/(1-df/len(y))**2
    return b[gcv.argmin()]


def model(x,y,name):
    if name=="ridge":return ridge(x,y)
    if name=="merged":
        b=basis(x[:,:K],y)
        return torch.cat((b.t@b.c,y.new_zeros((M-K,1))))
    order=REVERSE if name=="reverse" else torch.arange(M)
    b=basis(x[:,order],y)
    if name in ("dual","dual_joint"):
        c,_=conditional(x,y,b,K,name=="dual_joint")
        return b.t@c
    g=permits(b,K)
    if name=="all":g=torch.ones_like(g)
    if name=="path_gate":
        # The same evidence but all ancestors must also approve prediction.
        g=g*torch.prod(1-A+A*g[:,None],dim=0)
    if name=="raw_gate":
        q=b.q[:,:K]
        r=x[:,K:]-q@(q.T@x[:,K:])
        raw=r/torch.linalg.vector_norm(r,dim=0)
        variance=b.error.square().sum()/(len(x)-M-1)+1e-12
        weak=support(raw.T@y,variance)[:,None]*(b.t@b.c)[K:]
        root=b.t[:K,:K]@(q.T@(y-x[:,K:]@weak))
        return torch.cat((root,weak))
    return (b.t@(g[:,None]*b.c))[torch.argsort(order)]


def evaluate(seed):
    data,noise,test,delta,rng=features(seed)
    for n in (256,1024):
        x0=data[:n]
        x=x0-x0.mean(0)
        for case,ids in CASES.items():
            b=torch.zeros(M,1)
            b[:K,0]=torch.tensor([120.,-15.,4.])
            if ids:b[ids,0]=torch.tensor([1.,-1.,1.])
            if case=="weak":b[K:]*=.3
            raw=x0@b+noise[:n]
            if case=="perm":raw=raw[rng.permutation(n)]
            y=raw-raw.mean(0)
            mu=test@b
            # Identify affected channels from the generative graph, only for scoring.
            live=torch.zeros(M,dtype=torch.bool)
            if ids:
                live[ids]=True
                live|=A[:,ids].sum(1)>0
            live=live[K:]
            truth=(delta@b).squeeze(-1)
            energy=truth.square().mean(0)
            assert torch.equal(energy>0,live)
            for name in ARMS:
                start=time.perf_counter()
                bh=model(x,y,name)
                seconds=time.perf_counter()-start
                pred=(test-x0.mean(0))@bh+raw.mean(0)
                err=((delta@bh).squeeze(-1)-truth).square().mean(0)
                mse=(pred-mu).square().mean()
                row=dict(seed=seed,n=n,case=case,arm=name,seconds=seconds,mse=mse.item(),
                         r2=(1-mse/(mu-raw.mean()).square().mean()).item(),
                         hidden=(1-err[live].sum()/energy.sum()).item() if ids else None,
                         net=(1-err.sum()/energy.sum()).item() if ids else None,
                         private_half=int((err[np.array(ids,dtype=int)-K]<.5*energy[np.array(ids,dtype=int)-K]).sum()),
                         decoy=err[~live].mean().item(),detail_norm=bh[K:].norm().item())
                if not all(v is None or np.isfinite(v) for j,v in row.items() if j not in ("case","arm")):
                    raise FloatingPointError(row)
                yield row


def save(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(out,first,count):
    out.mkdir(exist_ok=True)
    cfg=dict(first=first,count=count,arms=ARMS,cases=CASES,torch=torch.__version__,
             numpy=np.__version__,python=platform.python_version(),seeds="paired, nested train",
             sources={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                      for f in ("matrices.py","pilot.py")})
    (out/"manifest.json").write_text(json.dumps(cfg,indent=2))
    rows=[]
    with torch.no_grad():
        for seed in range(first,first+count):
            rows.extend(evaluate(seed))
            save(out/"raw.tmp",rows)
            (out/"raw.tmp").replace(out/"raw.tsv")
            print(len(rows),"of",2*len(CASES)*len(ARMS)*count,flush=True)
    means=[]
    for n in (256,1024):
        for case in CASES:
            for name in ARMS:
                s=[r for r in rows if (r["case"],r["arm"],r["n"])==(case,name,n)]
                means.append(dict(n=n,case=case,arm=name,**{j:np.mean([r[j] for r in s]) if s[0][j]!=None else None
                               for j in list(rows[0])[4:]}))
    save(out/"means.tsv",means)
    with zipfile.ZipFile(out/"results.zip","w",zipfile.ZIP_DEFLATED) as z:
        for fn in ("manifest.json","raw.tsv","means.tsv"):z.write(out/fn,fn)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--first",type=int,default=9301)
    ap.add_argument("--count",type=int,default=24)
    args=ap.parse_args()
    main(args.out,args.first,args.count)
