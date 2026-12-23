"""Paired tests, atomic checkpoints, raw TSV and summaries. One BLAS thread."""
import argparse, csv, json, time, hashlib, platform, io, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from explore import fit,BASELINES,ARMS,activate
from joint import joint, JOINT, TANGENT
from attention import attention, ATTN
from shift import shifted
from experiment import PILOT, evaluate
from fog_cases import generate,Setting
import fog_model as fm
import predictive as pc
from report import tsv

ROOT=Path(__file__).resolve().parent
edge=PILOT[4]
hard=PILOT[3]
DEV=(hard,edge,replace(edge,case="perm",permute=True),replace(edge,case="null120",null=True))
PANELS={"dev":(6101,8,DEV,BASELINES+ARMS)}

WIDE=replace(edge,case="wide")
PANELS["attn"]=(6101,8,DEV+(WIDE,),ATTN+("anchor_low","split","fixed"))

PANELS["joint"]=(6101,8,DEV+(WIDE,),JOINT[len(TANGENT):])
PANELS["tangent"]=(6101,8,(hard,edge,WIDE),TANGENT[1:])
CONFIRM=(hard,replace(edge,case="mid",n=512),edge,WIDE,PILOT[1],DEV[2],DEV[3])
PANELS["confirm"]=(7101,16,CONFIRM,BASELINES+("anchor_low","split","fixed","tangent","still","damped","screen","exact"))

def measure(seed,p,modes):
    source=shifted if p.case.startswith("wide") else generate
    train,val,(x,u,y,mu),k,(ids,ang),live,xp,up,target=source(seed,p)
    f=p.families
    a=k-f
    scale=np.mean((y-train[2].mean(0))**2)
    power=np.mean(target**2,axis=(0,2))
    weak=power[a:]
    for mode in modes:
        before=time.perf_counter()
        if mode in fm.MODES:
            w,b,offset,at,*_=fm.fit(mode,train,val,k,p.tau)
            assert np.array_equal(at,np.arange(len(w)))
        elif mode in JOINT:
            w,b,offset=joint(train,k,p.tau,mode)
        elif mode in ATTN:
            w,b,offset=attention(train,k,p.tau,mode)
        elif mode in pc.WARM:
            w,b,offset=pc.fit_new(mode,train,None,k,p.tau)
        else:
            w,b,offset=fit(mode,train,k,p.tau)
        seconds=time.perf_counter()-before
        h=activate(x,u,w,p.tau)[0]
        pred=h@b+offset
        diff=activate(xp,up,w[f:],p.tau)[0]-h[:,f:]
        response=diff[:,:,None]*b[None,f:,:]
        err=np.mean((response[:,live]-target)**2,axis=(0,2))[a:]
        decoy=np.mean(response[:,~live]**2,axis=(0,2))
        hidden=1-err.sum()/weak.sum() if not p.null else None
        net=hidden-decoy.sum()/weak.sum() if not p.null else None
        row=dict(case=p.case,seed=seed,mode=mode,n=p.n,seconds=seconds,
                 excess=np.mean((pred-mu)**2),r2=1-np.mean((pred-y)**2)/scale,
                 hidden=hidden,net=net,null_mse=decoy.mean(),max_decoy=decoy.max(),
                 hidden_mse=err.mean(),weak_power=weak.mean(),
                 recovered=int(np.sum(err<weak)),half=int(np.sum(err<.5*weak)),
                 angle=np.mean(np.abs(w[ids[k:]]-ang[k:])) if not p.null else None,
                 decoy_motion=np.mean(np.abs(w[f:][~live])),
                 parent_angle=np.mean(np.abs(w[:f]-ang[:f])),
                 hidden_norm=np.mean(np.linalg.norm(b[ids[k:]],axis=1)))
        if not all(v is None or np.isfinite(v) for j,v in row.items() if j not in ("case","mode")):
            raise FloatingPointError(row)
        yield row

def cell(out,p,seed,modes):
    dest=out/f"{p.case}_{seed}.json"
    if dest.exists():
        rows=json.loads(dest.read_text())
        if [r['mode'] for r in rows]!=list(modes) or any((r['case'],r['seed'],r['n'])!=(p.case,seed,p.n) for r in rows):
            raise ValueError(dest)
        return 0
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(measure(seed,p,modes)),allow_nan=False))
    tmp.replace(dest)
    return 1

def run(name,workers,partial=False):
    first,count,cases,modes=PANELS[name]
    out=Path(name)
    folder=out/"cells"
    folder.mkdir(exist_ok=True,parents=True)
    sources=["joint.py","attention.py","shift.py","pilot.py","explore.py","../fog_model.py","../gates.json","../fog_cases.py","../credit/experiment.py","../credit/predictive.py","../credit/report.py"]
    config=dict(first=first,count=count,cases=[asdict(p) for p in cases],modes=list(modes),
                python=platform.python_version(),numpy=np.__version__,workers=workers,
                sources={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources})
    cfg=out/"config.json"
    if cfg.exists():
        if json.loads(cfg.read_text())!=config:raise ValueError("Changed config, use a fresh directory")
    elif partial or any(folder.iterdir()):raise ValueError("Missing manifest")
    else:cfg.write_text(json.dumps(config,indent=2)+"\n")
    jobs=[(p,s) for s in range(first,first+count) for p in cases]
    if not partial:
        start=time.monotonic()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(cell,folder,p,s,modes) for p,s in jobs]
            fresh=0
            for i,future in enumerate(as_completed(futures),1):
                fresh+=future.result()
                if i%max(1,len(jobs)//20)==0 or i==len(jobs):
                    print(f"{i}/{len(jobs)}  new {fresh}  elapsed {time.monotonic()-start:.1f}s",flush=True)
    rows=[]
    for p,s in jobs:
        path=folder/f"{p.case}_{s}.json"
        if partial and not path.exists(): continue
        rows.extend(json.loads(path.read_text()))
    if not rows:raise ValueError("No fits")
    means=[]
    for p in cases:
        for mode in modes:
            group=[r for r in rows if (r["case"],r["mode"])==(p.case,mode)]
            if not group:continue
            d=dict(case=p.case,mode=mode,seeds=len(group))
            for j in group[0]:
                if j not in ("case","mode","seed","n"):
                    d[j]=np.mean([r[j] for r in group]) if group[0][j]!=None else None
            means.append(d)
    suffix="_partial" if partial else ""
    for key,data in [("raw",rows),("means",means)]:
        (out/(key+suffix+".tsv")).write_text(tsv(data))
    dst=out/(name+suffix+".zip")
    with zipfile.ZipFile(dst.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for fn in ("config.json","raw"+suffix+".tsv","means"+suffix+".tsv"):z.write(out/fn,fn)
    dst.with_suffix(".tmp").replace(dst)
    print(len(rows),"fits",dst.resolve())

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("panel",choices=PANELS)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    run(args.panel,args.workers,args.partial)
