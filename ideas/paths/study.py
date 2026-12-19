"""Fit, mine, then independently evaluate. Run from ideas/paths."""
import argparse
import csv
import gzip
import io
import itertools
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[var]='1'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'competition'))
import numpy as np
import deep
import mine

STEPS = (0,8,32,128,256)
TASKS = ('weak','strong','shuffled')


def data(seed, task):
    g = np.random.default_rng([seed, 196])
    all_rows = np.array(list(itertools.product((-1.,1.), repeat=12)))
    def draw(parity):
        rows = g.permutation(all_rows[all_rows.prod(axis=1)==parity])
        groups = np.unique(rows[:,:4],axis=0)
        return g.permutation(np.vstack([rows[(rows[:,:4]==a).all(1)][:32] for a in groups]))
    train, test = draw(1), draw(-1)
    rot = np.linalg.qr(g.normal(size=(76,76)))[0]
    scale = 1. if task=='weak' else 5.
    def encode(s):
        tags = g.normal(size=(len(s),64))*scale/8
        return s@rot[:12] + tags@rot[12:]
    def events(s):
        return np.column_stack([(s[:,:2]>0).all(1), (s[:,:4]>0).all(1)])
    def target(m):
        return (m-[.25,.0625])@[2.,-3.]
    x, xt = encode(train), encode(test)
    a, b = events(train), events(test)
    y = target(a)+g.normal(size=len(a))*.2
    if task == 'shuffled':
        y = g.permutation(y)
    return x, y, xt, target(b), b


def run(pair):
    seed, task = pair
    x, y, xt, truth, events = data(seed, task)
    rare = events[:,1]
    results, units = [], []
    for step,net in deep.train(x,y,deep.start(seed,x.shape[1]),STEPS,.004):
        record = mine.trace(x,net)
        selections = [mine.mine(net,record,layer) for layer in range(3)]
        test = mine.trace(xt,net)
        base = test[2]-truth
        for layer,(eligible,winners,info) in enumerate(selections):
            h = test[0][layer]
            d = mine.deletion(net,test,layer,np.arange(h.shape[1]))
            concept = np.abs(mine.correlations(h,events))
            effect = mine.energy(d)
            def evaluate(coef):
                offset = h*coef-d
                ratio = mine.ratios(offset,d)
                ratio[effect<1.e-14] = np.nan
                delta = (base[:,None]+offset)**2-base[:,None]**2
                return dict(ratio=ratio, success=(ratio<=.1).astype(float),
                            delta=delta.mean(0), rare_delta=delta[rare].mean(0),
                            distortion=mine.energy(offset), delete_mse=effect,
                            delete_delta=((base[:,None]-d)**2-base[:,None]**2).mean(0),
                            parent=concept[:,0], exception=concept[:,1],
                            alignment=concept.max(1))
            metrics = evaluate(info['beta'])
            direct = evaluate(info['slope'])
            common = dict(seed=seed,task=task,step=step,layer=layer+1)
            for i in range(h.shape[1]):
                units.append(dict(**common,unit=i,eligible=int(i in eligible),
                    chosen=int(i==winners['finite']),**{k:v[i] for k,v in info.items()},
                    **{k:v[i] for k,v in metrics.items()}))
            for method,idx in dict(**winners,random=-1,gradient_only=winners['derivative']).items():
                cells = eligible if idx==-1 else [idx]
                table = direct if method=='gradient_only' else metrics
                results.append(dict(**common,method=method,unit=idx,original=np.mean(base**2),
                    original_rare=np.mean(base[rare]**2),
                    **{k:np.mean(v[cells]) for k,v in table.items()},
                    **{k:np.mean(info[k][cells]) for k in ('cofire','fit','cancel','breadth')}))
            i = winners['finite']
            pred = mine.rewritten(xt,net,layer,[i],info['beta'][[i]])
            np.testing.assert_allclose(pred,test[2]-d[:,i]+h[:,i]*info['beta'][i],atol=1.e-10)
    return results, units


def write(file, rows):
    with io.StringIO() as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t',lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k:format(v,'.9g') if isinstance(v,float) else v for k,v in row.items()})
        raw = stream.getvalue().encode()
        if file in ('edits.tsv','sources.tsv'):
            (ROOT/(file+'.gz')).write_bytes(gzip.compress(raw,mtime=0))
        else:
            (ROOT/file).write_bytes(raw)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    pairs = list(itertools.product(range(19101,19117),TASKS))
    rows,units=[],[]
    with ProcessPoolExecutor(args.workers) as pool:
        for j,(a,b) in enumerate(pool.map(run,pairs),1):
            rows.extend(a)
            units.extend(b)
            if j%6==0:
                print(j,'/',len(pairs),flush=True)
    write('edits.tsv',rows)
    write('sources.tsv',units)
