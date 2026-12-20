"""Atomic case/seed checkpoints. Start with --pilot or --search."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time
from experiment import evaluate, PILOT, MODES, np

HERE = Path(__file__).resolve().parent


def manifest(panel,first,count,modes):
    files = ["experiment.py","predictive.py","../fog_model.py","../fog_cases.py","../gates.json"]
    return dict(first=first,count=count,cases=[asdict(p) for p in panel],modes=list(modes),
                python=platform.python_version(),numpy=np.__version__,
                sources={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in files})


def task(out,p,seed,modes):
    path = out/f"{p.case}_{seed}.json"
    if path.exists():
        records = json.loads(path.read_text())
        if ([r["mode"] for r in records]!=list(modes) or
            any(r["case"]!=p.case or r["seed"]!=seed for r in records)):
            raise ValueError(f"Invalid checkpoint {path}")
        return False
    results = list(evaluate(seed,p,modes))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results,allow_nan=False)+"\n")
    tmp.replace(path)
    return True


def run(out,workers,panel,first,count,modes=MODES):
    cfg = manifest(panel,first,count,modes)
    config = out/"config.json"
    cells = out/"cells"
    cells.mkdir(exist_ok=True,parents=True)
    if config.exists():
        if json.loads(config.read_text())!=cfg:
            raise ValueError("Experiment changed. Use a fresh directory.")
    elif any(cells.iterdir()):
        raise ValueError("Existing checkpoints have no config")
    else:
        config.write_text(json.dumps(cfg,indent=2,sort_keys=True)+"\n")
    start = time.monotonic()
    fresh = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(task,cells,p,seed,modes) for seed in range(first,first+count) for p in panel]
        total = len(tasks)
        for i,future in enumerate(as_completed(tasks),1):
            fresh += int(future.result())
            if i in (1,total) or i%max(1,total//100)==0:
                elapsed = time.monotonic()-start
                left = f"{elapsed*(total-i)/fresh:.0f}s" if fresh else "pending"
                print(f"{i}/{total}  {fresh} new  elapsed {elapsed:.1f}s  approx left {left}",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    if args.pilot:
        run(args.out,args.workers,PILOT,4001,8)
    else:
        from search import SEARCH, ARMS
        run(args.out,args.workers,SEARCH,5101,60,ARMS)
