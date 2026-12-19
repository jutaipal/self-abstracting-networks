"""Measurements on all 16,384 crossings at each diagnostic checkpoint."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from algebra import contrast,corr
from trial import task,hidden,grid,behavior,checkpoints,pair_inputs

HERE = Path(__file__).resolve().parent
CASES = [('simplex',1),('simplex',3),('simplex',5),('simplex',10),('dense',5)]
MODES = ('none','pca_out','cofire','hebb','linear','shuffled','back','both','double',
         'no_self','paired_h','wrong_h','paired_z','delta_x')


def stats(x,y,probe,net,h):
    """Scalar summaries of the raw firing and signed contribution matrices."""
    train_h = hidden(x,net)
    v = net[2]
    result = {}
    for name,a in [('relu',train_h),('gate',train_h>0)]:
        c = corr(a)
        off = c[np.triu_indices(len(c),1)]
        result[name+'_abs'] = abs(off).mean()
        result[name+'_pc1'] = np.linalg.eigvalsh(c)[-1]/np.trace(c)
    parts = contrast(h)
    for name,op in [('diag',lambda m: np.trace(m)),('read',lambda m:m.sum())]:
        values = np.array([op(v[:,None]*p*v) for p in parts])
        for field,fraction in zip(('state','tag','interaction'),values/values.sum()):
            result[name+'_'+field] = fraction
    rule = probe[2]@[2.,-3.]
    a = (rule @ h.mean(1))*v/(rule@rule)
    b = (y @ h.mean(0))*v/(y@y)
    result['axis_cosine'] = a@b / max(np.linalg.norm(a)*np.linalg.norm(b),1e-15)
    return result


def one(job):
    code,scale,seed = job
    x,y,probe = task(seed,scale,code)
    trace,final = [],[]
    for mode in MODES:
        views = (pair_inputs(x,probe[1],seed,mode=='wrong_h')
                 if mode in ('wrong_h','paired_z','paired_h','delta_x') else None)
        for step,net in checkpoints(x,y,seed,mode,views=views):
            if mode!='none' and step!=256:
                continue
            h = grid(net,probe)
            row = dict(code=code,scale=scale,seed=seed,mode=mode,step=step)
            row.update(behavior(x,y,probe,net,h))
            if step==256:
                final.append(row.copy())
            if mode=='none':
                row.update(stats(x,y,probe,net,h))
                trace.append(row)
    return trace,final


def write(name,rows):
    with (HERE/name).open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:f'{v:.8g}' if isinstance(v,float) else v for k,v in row.items()})


if __name__=='__main__':
    jobs = [(a,b,s) for a,b in CASES for s in range(9201,9217)]
    history,edits = [],[]
    with ProcessPoolExecutor(4) as executor:
        for i,(trace,final) in enumerate(executor.map(one,jobs),1):
            history.extend(trace)
            edits.extend(final)
            if i%8==0:
                print(i,len(jobs),flush=True)
    write('history.tsv',history)
    write('edits.tsv',edits)
