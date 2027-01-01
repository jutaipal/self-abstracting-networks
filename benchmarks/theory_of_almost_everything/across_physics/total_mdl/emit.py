"""H-ASA proposal pass. The stop for continuing a pursuit uses a direct-code bound."""
import struct, json, gzip
import numpy as np
from pathlib import Path
from extend import get,SEED,task,data,directors
from experiment import diagnostics,control,E,generate
from language import correction
from edges import tree
from wire import atom,features,kind,evaluate,baseline

OUT=Path("results")
SEED_NULL=114011


def tasks():
    ts=list(get())+[task(d) for d in data()]
    assert len(ts)==42 and sum(len(t.y) for t in ts)==12663
    return ts


def tails(f,y,menu,maxterms):
    # Continue native 20-step paths as far as a local parameter payload
    # could possibly tie direct coding. Stop on exhausted rank or small gain.
    a,g,h,keys=f
    if maxterms<=21:return
    norm=np.sqrt((a*a).sum(0))
    for fam in ("formula","generic","graph","hybrid"):
        path=[m for m in menu if m.family==fam]
        if not path or path[-1].raw[0]!=21:continue
        idx=[j for j,v in struct.iter_unpack("<Hf",path[-1].raw[1:])]
        live=norm>1.e-10
        live[idx]=False
        if fam in ("generic","formula"):live[g if fam=="generic" else h:]=False
        if fam=="graph":live[:h]=False
        while len(idx)<maxterms and len(idx)<len(y)-1 and live.any():
            residual=y-a[:,idx]@np.linalg.lstsq(a[:,idx],y,rcond=1.e-7)[0]
            ids=np.flatnonzero(live)
            gain=np.abs(a.T@residual)[ids]/norm[ids]
            if gain.max()<=1.e-12*max(1.,np.linalg.norm(y)):break
            j=ids[np.argmax(gain)]
            live[j]=False
            idx.append(j)
            yield fam,tuple(idx)


def encode_one(t,idx,director,null):
    tr,va,te=t.parts(SEED)
    sd=t.y[tr].std()
    full=np.ones(len(t.y),bool)
    y=t.y
    if null:
        rng=np.random.default_rng(SEED_NULL+idx)
        # Keep spectra groups intact. Use distinct mass blocks within each run.
        if t.kind=="run":
            sign=rng.choice([-1,1],size=(len(y)+11)//12)
            y=y[tr].mean()+(y-y[tr].mean())*sign[np.arange(len(y))//12]
        else:
            y=control(t,full,y[tr].mean(),rng)
    f=features(t.name,t.x)
    a,g,h,keys=f
    parent=tree(kind(t.name),t.x)
    def residual(err,e):
        step=1.99999*sd*e
        q=np.rint(err/step)
        if not np.isfinite(q).all() or max(abs(q.min()),abs(q.max()))>=2**48: return None
        q=q.astype(np.int64)
        u=correction(q)
        hops=q.copy()
        hops[1:]-=q[parent[1:]]
        v=correction(hops)
        return u if len(u)<=len(v) else bytes([32|v[0]])+v[1:]
    entries={}
    for e in ((.1,) if null else E):
        act,_=director.choose_action(diagnostics(a,g,h,full,y,e*sd/y.std()))
        direct=residual(y,e)
        entries[e]=dict(name=t.name,sd=sd,n=len(y),e=e,null=null,route=act,raw=direct.hex(),
                        candidates=[],tested=0,extended=0)
    maxterms=max((len(bytes.fromhex(row["raw"]))-1)//2 for row in entries.values())
    menu=generate(a,g,h,full,y)
    props={}
    for m in menu:
        ids=tuple(sorted(j for j,v in struct.iter_unpack("<Hf",m.raw[1:])))
        props.setdefault(ids,set()).add(m.family)
    extended=set()
    for fam,ids in tails(f,y,menu,maxterms):
        ids=tuple(sorted(ids))
        props.setdefault(ids,set()).add(fam)
        extended.add(ids)
    def propose(program,weights,groups,long=False):
        for width in ((4,2) if len(weights) else (4,)):
            if not np.all(np.isfinite(weights)): raise ValueError("invalid regression")
            if len(weights) and abs(weights).max()>np.finfo("<f%d"%width).max:continue
            vec=np.array(weights,dtype="<f%d"%width)
            if len(vec)*width>maxterms*2:continue
            z=evaluate(t.name,t.x,f,program,vec.astype(float))
            for e,row in entries.items():
                rawlen=len(row["raw"])//2
                if vec.nbytes>=rawlen:continue
                row["tested"]+=1
                row["extended"]+=int(long)
                r=residual(y-z,e)
                if r is None or len(r)+vec.nbytes>=rawlen:continue
                row["candidates"].append(dict(program=program,groups=sorted(groups),w=vec.tobytes().hex(),
                                        width=width,r=r.hex(),gain=rawlen-len(r)-vec.nbytes))
    for ids,groups in props.items():
        if len(ids)>maxterms:continue
        w=np.linalg.lstsq(a[:,ids],y,rcond=1.e-7)[0]
        propose(tuple(keys[j] for j in ids),w,groups,ids in extended)
    if atom(t.name) or t.name in ("Eclipsing","ProperMotion"):
        head,b=baseline(t.name,t.x)
        for m in range(b.shape[1]):
            w=np.linalg.lstsq(b[:,1:m+1],y-b[:,0],rcond=1.e-8)[0] if m else []
            propose((head,)+tuple("orb"+str(i) for i in range(m)),w,{"external"})
    return list(entries.values()),y


def save(rows,path):
    buf="".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in rows)
    path.write_bytes(gzip.compress(buf.encode("ascii"),mtime=0))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    _,director=directors()
    print("H-ASA directors match original frozen experiment.",flush=True)
    ts=tasks()
    for null in (0,1):
        rows=[]
        for i,t in enumerate(ts):
            z,_=encode_one(t,i,director,null)
            rows+=z
            print(null,i,t.name,sum(u["tested"] for u in z),sum(len(u["candidates"]) for u in z),flush=True)
        save(rows,OUT/("null_menu.json.gz" if null else "menu.json.gz"))
