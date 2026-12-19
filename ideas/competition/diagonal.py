"""Matched ablation. Only the diagonal, activation or row alignment changes."""
from concurrent.futures import ProcessPoolExecutor

from trial import task,checkpoints,behavior
from run import write

MODES = ('none','linear','include_self','no_self','no_self_linear','no_self_shuffled')


def one(job):
    code,scale,seed = job
    x,y,probe = task(seed,scale,code)
    rows = []
    for mode in MODES:
        net = next(checkpoints(x,y,seed,mode,checks=(256,)))[1]
        rows.append(dict(code=code,scale=scale,seed=seed,mode=mode,
                         **behavior(x,y,probe,net)))
    return rows


if __name__=='__main__':
    cases = [('simplex',5),('simplex',10),('dense',5),('dense',10)]
    jobs = [(a,b,s) for a,b in cases for s in range(9401,9417)]
    with ProcessPoolExecutor(4) as ex:
        all_rows = []
        for i,rows in enumerate(ex.map(one,jobs),1):
            all_rows.extend(rows)
            if i%8==0:
                print(i,len(jobs),flush=True)
    write('diagonal.tsv',all_rows)
