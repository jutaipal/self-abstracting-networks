"""CPU pilot or sample-size sweep. Atomic checkpoints per seed, n and case."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from study import CASES, evaluate

FIELDS = ('weak','total','fp','fwer','strong','rare','interaction','private',
          'mixed','screen','expected','risk','mse','alignment','fit_ns')


def save_tsv(path,rows):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(f.getvalue())
    tmp.replace(path)


def summarize(out, rows):
    groups, runs = {}, {}
    for r in rows:
        groups.setdefault((r['n'],r['case'],r['method']),[]).append(r)
        runs.setdefault((r['seed'],r['case'],r['method']),[]).append(r)
    reference = "recursive2" if rows[-1]["method"]=="recursive2" else "recursive"
    summary, paired, costs = [], [], []
    for (n,case,method),data in groups.items():
        key = dict(n=n,case=case,method=method,seeds=len(data))
        m = np.array([[r[f] for f in FIELDS] for r in data])
        summary.append(dict(**key,**dict(zip(FIELDS,m.mean(0)))))
        if method != reference:
            ref = groups[n,case,reference]
            assert [r['seed'] for r in data] == [r['seed'] for r in ref]
            deltas = np.array([[r[f] for f in FIELDS] for r in ref])-m
            row = key.copy()
            for j,f in enumerate(FIELDS):
                diff = deltas[:,j]
                row[f] = diff.mean()
                row[f+'_se'] = diff.std(ddof=1)/np.sqrt(len(data)) if len(data)>1 else ''
            paired.append(row)
    for (seed,case,method),data in runs.items():
        total = 0
        for r in sorted(data,key=lambda r:r['n']):
            total += r['fit_ns']
            solved = r['weak']>=2 and r['fp']==0 and r['risk']<=.035
            if solved:
                break
        costs.append(dict(seed=seed,case=case,method=method,solved=int(solved),
                          last_n=r['n'],cumulative_fit_ns=total))
    for name,table in [('raw',rows),('summary',summary),('paired',paired),('cost',costs)]:
        save_tsv(out/(name+'.tsv'),table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--second',action='store_true')
    p.add_argument('--seed',type=int,default=18000)
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--sizes',type=int,nargs='+',default=[512])
    args = p.parse_args()
    if args.count<1 or min(args.sizes)<128 or sorted(set(args.sizes))!=args.sizes:
        p.error('positive count and strictly increasing sample sizes >=128 required')
    warnings.simplefilter('error', ConvergenceWarning)
    np.seterr(invalid='raise',over='raise',divide='raise')
    out = args.out
    ck = out/'checkpoints'
    ck.mkdir(exist_ok=True,parents=True)
    params = dict(second=args.second,seed=args.seed,count=args.count,sizes=args.sizes,cases=list(CASES),
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,platform=platform.platform(),
        threads={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        code={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
              for f in ('matrix.py','study.py','run.py','second.py')})
    manifest = out/'parameters.json'
    if manifest.exists() and json.loads(manifest.read_text())!=params:
        raise ValueError('different run parameters or source, choose a new output directory')
    manifest.write_text(json.dumps(params,indent=2)+'\n')
    jobs = [(s,n,c) for s in range(args.seed,args.seed+args.count)
            for n in args.sizes for c in CASES]
    rows = []
    start = time.monotonic()
    for i,(seed,n,case) in enumerate(jobs,1):
        file = ck/f'{seed}_{n}_{case}.npz'
        if not file.exists():
            data,raw = evaluate(seed,n,case,args.second)
            tmp = file.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,rows=json.dumps(data),**raw)
            tmp.replace(file)
        with np.load(file,allow_pickle=False) as f:
            data = json.loads(f['rows'].item())
        assert len(data)==(11 if args.second else 8) and all((r['seed'],r['n'],r['case'])==(seed,n,case) for r in data)
        rows.extend(data)
        elapsed = time.monotonic()-start
        print(f'{i}/{len(jobs)} {i/len(jobs):.1%} {seed} {n} {case} '
              f'{elapsed:.1f}s ETA {elapsed*(len(jobs)/i-1):.1f}s',flush=True)
    summarize(out,rows)


if __name__=='__main__':
    main()
