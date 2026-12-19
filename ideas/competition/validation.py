"""Fresh comparison of parameter-only edits and explicit paired transfer."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from trial import task,hidden,pair_inputs,behavior,checkpoints
from run import write
from reverse import paired_readout


def one(job):
    code,scale,seed = job
    x,y,probe = task(seed,scale,code)
    rows = []

    def record(name,net):
        rows.append(dict(code=code,scale=scale,seed=seed,mode=name,
                         **behavior(x,y,probe,net)))
    for mode in ('none','cofire','linear','gate_model','weight_cos','energy'):
        net = list(checkpoints(x,y,seed,mode,checks=(256,)))[-1][1]
        record(mode,net)
        if mode=='none':
            w,b,v,c = net
            for wrong in (False,True):
                views = pair_inputs(x,probe[1],seed,wrong)
                new_v,new_c,_ = paired_readout(hidden(x,net),hidden(views,net),v,c)
                record('keep_id' if wrong else 'keep_state',(w,b,new_v,new_c))
    return rows


if __name__=='__main__':
    jobs = [(a,b,s) for a,b in [('simplex',3),('simplex',5),('dense',5)]
            for s in range(9301,9313)]
    with ProcessPoolExecutor(4) as ex:
        all_rows = []
        for i,rows in enumerate(ex.map(one,jobs),1):
            all_rows.extend(rows)
            if i%6==0:
                print(i,len(jobs),flush=True)
    write('validation.tsv',all_rows)
