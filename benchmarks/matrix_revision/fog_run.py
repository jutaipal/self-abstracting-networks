"""Run from the directory containing fog_model.py. Interruptible and resumable."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from fog_cases import evaluate, settings
from fog_model import MODES

ROOT = Path(__file__).resolve().parent
SOURCES = ["fog_model.py","fog_cases.py","fog_run.py","gates.json"]


def one(folder,p,seed,steps):
    path = folder/f"{p.case}_{seed}.json"
    if path.exists():
        records = json.loads(path.read_text())
        if ([r["mode"] for r in records]!=list(MODES) or
                any(r["seed"]!=seed or r["case"]!=p.case or r["n"]!=p.n for r in records)):
            raise ValueError(f"Invalid existing checkpoint {path}")
        return False
    records = list(evaluate(seed,p,steps))
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(records,allow_nan=False))
    temp.replace(path)
    return True


def run(args):
    panel = settings(args.sweep)
    if args.case:
        panel = [p for p in panel if p.case in args.case]
        if {p.case for p in panel}!=set(args.case):
            raise ValueError("Unknown case")
    if min(args.seeds,args.steps,args.workers)<1 or args.first<0:
        raise ValueError("Use positive counts and nonnegative seeds")
    manifest = dict(first=args.first,seeds=args.seeds,steps=args.steps,
                    cases=[asdict(p) for p in panel],methods=MODES,python=platform.python_version(),
                    numpy=np.__version__,sources={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest()
                                              for s in SOURCES})
    config = json.dumps(manifest,sort_keys=True,indent=2)+"\n"
    path = args.out/"config.json"
    folder = args.out/"cells"
    folder.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text()!=config:
            raise ValueError("Different experiment, code or runtime. Use a new output folder.")
    else:
        if any(folder.iterdir()):
            raise ValueError("Checkpoints without config")
        path.write_text(config)
    started = time.perf_counter()
    new = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one,folder,p,s,args.steps)
                   for s in range(args.first,args.first+args.seeds) for p in panel]
        total = len(futures)
        for i,f in enumerate(as_completed(futures),1):
            new += int(f.result())
            if i==1 or i==total or i % max(1,total//100)==0:
                elapsed = time.perf_counter()-started
                eta = f"{elapsed*(total-i)/new:.0f}s" if new else "pending"
                print(f"{i}/{total}  {new} new  elapsed {elapsed:.1f}s  approx left {eta}",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--first",type=int,default=2001)
    cli.add_argument("--seeds",type=int,default=8)
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--steps",type=int,default=8)
    cli.add_argument("--sweep",action="store_true")
    cli.add_argument("--case",action="append")
    cli.add_argument("--out",type=Path,required=True)
    run(cli.parse_args())
