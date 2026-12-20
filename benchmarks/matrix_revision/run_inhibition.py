"""Evaluate all updates on matched tasks and retain every trajectory."""
import csv
import json
from pathlib import Path
import numpy as np
from inhibition import components, unroll, START
from inhibition_cases import batch, CASES


def assess(seed_list, case, mode, pars):
    x,y,b,xt,_,mu,weak = batch(seed_list,case)
    initial = (START,np.array([[1.,10.]])) if case=="swapped" else None
    states,log = unroll(x,y,b,mode,pars,initial=initial)
    parts = components(xt,b,states[:,-1,0],states[:,-1,1])
    mse = ((parts.sum(2)-mu)**2).mean((1,2))
    err = ((parts[:,:,1]-weak)**2).mean((1,2))
    power = (weak**2).mean((1,2))
    for i,seed in enumerate(seed_list):
        w,a = states[i,:,0,1],states[i,:,1,1]
        yield (dict(seed=seed,case=case,mode=mode,mse=mse[i],weak_mse=err[i],power=power[i],
                    centre=w[-1],amplitude=a[-1],max_inward=1.-w.min(),
                    max_excursion=np.max(np.abs(w-1.)),min_amp=a.min(),
                    crossed=int(w.min()<.5),faded=int(a.min()<.5),
                    reversed=int(np.any(states[i,:,0,0]>=w))),
               dict(seed=seed,case=case,mode=mode,w=states[i,:,0].tolist(),
                    a=states[i,:,1].tolist(),q=log[i,:,0].tolist(),damping=log[i,:,1].tolist()))


def run():
    params = json.loads(Path("gates.json").read_text())
    seeds = range(1101,1131)
    with Path("inhibition_run.tsv").open("x",newline="") as f, Path("inhibition_paths.jsonl").open("x") as g:
        writer = None
        for case in CASES:
            for mode in ("frozen","independent","joint","cosine",*params):
                pars = np.array(params[mode]["theta"]) if mode in params else None
                for row,trace in assess(seeds,case,mode,pars):
                    if writer is None:
                        writer = csv.DictWriter(f,row.keys(),delimiter="\t",lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    g.write(json.dumps(trace,separators=(",",":"),allow_nan=False)+"\n")
            print(case,flush=True)


if __name__=="__main__":
    run()
