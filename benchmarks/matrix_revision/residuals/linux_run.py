"""Atomic per-seed checkpoints. Safe to resume or take a read-only partial snapshot."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv,fcntl,hashlib,io,json,math,os,platform,time,zipfile
from pathlib import Path
from linux_panel import MODES,GRID,SIGNALS,FIRST,COUNT,run_seed,torch,np

HERE=Path(__file__).resolve().parent
FILES=("linux_panel.py","linux_run.py","matrices.py","groups.py","pilot.py","learn.py","linux.sh","LINUX.md","test_matrices.py","test_linux.py")


def config(smoke):
    return dict(first=10981 if smoke else FIRST,count=2 if smoke else COUNT,grid=GRID,
                modes=MODES,signals=SIGNALS,python=platform.python_version(),numpy=np.__version__,
                torch=str(torch.__version__),threads=1,
                sha256={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in FILES})


def validate(data,s):
    expected=[(n,c,a) for n,c in GRID for a in MODES]
    if data["seed"]!=s or [(r["n"],r["case"],r["arm"]) for r in data["rows"]]!=expected:
        raise ValueError(f"Misaligned checkpoint {s}")
    if [(r["permuted"],r["mode"]) for r in data["learn"]]!=[(p,a) for p in (0,1) for a in ("start","learn")]:
        raise ValueError(f"Learned directions missing for {s}")
    for row in data["rows"]+data["learn"]:
        if row["seed"]!=s:raise ValueError("Seed mismatch")
        for key,x in row.items():
            if key in ("arm","case","mode"):continue
            if x is None and (key=="solved" and row["case"] in ("perm","null") or
                              key in ("net","hidden") and row["case"]=="null"):continue
            if x is None or not math.isfinite(x):raise ValueError((s,key,x))
    return data


def atomic(file,content):
    tmp=file.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(file)


def worker(folder,seed):
    begin=time.monotonic()
    output=validate(run_seed(seed),seed)
    atomic(folder/f"{seed}.json",json.dumps(output,allow_nan=False,separators=(",",":")))
    return seed,time.monotonic()-begin


def tsv(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,list(rows[0]),delimiter="\t",lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def report(out,allseeds,partial):
    folder=out/"cells"
    raw,learn,found=[],[],[]
    for seed in allseeds:
        file=folder/f"{seed}.json"
        if partial and not file.exists():continue
        data=validate(json.loads(file.read_text()),seed)
        raw.extend(data["rows"])
        learn.extend(data["learn"])
        found.append(seed)
    if not found:raise ValueError("No complete seeds yet")
    blocks=defaultdict(list)
    for r in raw:blocks[(r["n"],r["case"],r["arm"])].append(r)
    means,pairs=[],[]
    for n,c in GRID:
        armdata={}
        for arm in MODES:
            group=blocks[n,c,arm]
            assert [r["seed"] for r in group]==found
            stats={j:np.array([r[j] for r in group]) for j in list(group[0])[4:] if group[0][j] is not None}
            armdata[arm]=stats
            avg={j:(stats[j].mean() if j in stats else None) for j in list(group[0])[4:]}
            hits=int(stats["solved"].sum()) if "solved" in stats else 0
            means.append(dict(n=n,case=c,arm=arm,seeds=len(group),**avg,
                              seconds_per_success=stats["seconds"].sum()/hits if hits else None))
        for other in MODES:
            if other=="tree":continue
            for j in ("net","hidden","mse","private_half","decoy","solved","seconds"):
                if j not in armdata["tree"]:continue
                diff=armdata["tree"][j]-armdata[other][j]
                pairs.append(dict(n=n,case=c,tree_minus=other,metric=j,seeds=len(found),
                             delta=diff.mean(),se=diff.std(ddof=1)/np.sqrt(len(found)) if len(found)>1 else None,
                             positive=int((diff>0).sum()),negative=int((diff<0).sum())))
    lines=[f"Completed {len(found)}/{len(allseeds)} paired seeds, {len(raw)} fits, {len(learn)} direction readouts",
           "Primary weak n=512. Means for MSE, hidden skill, net skill, recovered out of three, decoy power and seconds."]
    for r in means:
        if r["n"]==512 and r["case"]=="weak":
            lines.append(r["arm"].ljust(13)+" ".join(f"{r[j]:.6g}" for j in ("mse","hidden","net","private_half","decoy","seconds")))
    summary="\n".join(lines)+"\n"
    dest=out/("matrix_partial.zip" if partial else "matrix_results.zip")
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        z.write(out/"config.json","config.json")
        for name,rows in (("raw",raw),("learn",learn),("means",means),("paired",pairs)):
            z.writestr(name+".tsv",tsv(rows))
        z.writestr("summary.txt",summary)
        z.writestr("completed.json",json.dumps(found))
        for path in FILES:z.write(HERE/path,"source/"+path)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise ValueError("Archive CRC error")
    tmp.replace(dest)
    if not partial:atomic(out/"summary.txt",summary)
    print(summary if not partial else f"Partial snapshot, {len(found)} seeds",dest,flush=True)
    return dest


def main(out,workers,smoke=False,partial=False,stop_after=None):
    if workers<1:raise ValueError("Workers must be positive")
    out=out.resolve()
    folder=out/"cells"
    folder.mkdir(exist_ok=True,parents=True)
    lock=(out/"run.lock").open("a")
    if not partial:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit("A worker pool is already writing this run")
    cfg=config(smoke)
    spec=json.dumps(cfg,sort_keys=True,indent=2)
    path=out/"config.json"
    if path.exists():
        if path.read_text()!=spec:raise ValueError("Changed code or environment. Existing results protected.")
    elif any(folder.iterdir()) or partial:raise ValueError("Missing run manifest")
    else:atomic(path,spec)
    seeds=list(range(cfg["first"],cfg["first"]+cfg["count"]))
    if partial:return report(out,seeds,True)
    todo=[]
    for s in seeds:
        cell=folder/f"{s}.json"
        if cell.exists():validate(json.loads(cell.read_text()),s)
        else:todo.append(s)
    prior=len(seeds)-len(todo)
    print(f"Resuming with {prior}/{len(seeds)} complete, {workers} CPU workers. Output {out}",flush=True)
    start=time.monotonic()
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(worker,folder,s) for s in todo[:stop_after]]
            for i,f in enumerate(as_completed(futures),1):
                s,duration=f.result()
                done=prior+i
                elapsed=time.monotonic()-start
                eta=elapsed*(len(seeds)-done)/i
                print(f"{done}/{len(seeds)} ({100*done/len(seeds):5.1f}%) seed {s} took {duration:.1f}s | elapsed {elapsed:.0f}s | ETA {eta:.0f}s",flush=True)
    return report(out,seeds,stop_after is not None)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--partial",action="store_true")
    a=parser.parse_args()
    main(a.out,a.workers,a.smoke,a.partial)
