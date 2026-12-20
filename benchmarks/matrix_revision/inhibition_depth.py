"""Long-run stress and calibrated smooth centre memory."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from inhibition import components, unroll
from inhibition_cases import batch, CASES

EXTRA = {
    "inward": (0.,.61,12.,1.,.98,0.),
    "equal_moves": (.32,1.45,12.,1.,1.,0.),
    "equal_smaller": (.32,1.,12.,.55,1.,0.),
    "equal_larger": (.32,1.,12.,1.8,1.,0.),
}
STAGES = ("scalar","joint","strength","similarity","gated","scalar_memory","gated_memory")


def parameters():
    return {k:np.array(v["theta"]) for k,v in json.loads(Path("gates.json").read_text()).items()}


def calibrate():
    x,y,b,xt,yt,_,_ = batch(range(1131,1171),"learn",96)
    grid = np.array([0.,.001,.01,.03,.1,.3,1.,3.,10.,30.,100.,300.,1000.,3000.])
    n = len(x)
    table = {}
    for name in ["scalar","gated"]:
        states,_ = unroll(*(np.tile(m,(len(grid),)+(1,)*(m.ndim-1)) for m in (x,y,b)),
                          mode=name,theta=parameters()[name],steps=64,
                          memory=np.repeat(grid,n)[:,None])
        pred = np.stack([components(xt,b,group[:,-1,0],group[:,-1,1]).sum(2)
                         for group in np.split(states,len(grid))])
        scores = np.mean((pred-yt)**2,axis=(1,2,3))
        table[name] = dict(grid=grid.tolist(),scores=scores.tolist(),chosen=float(grid[scores.argmin()]))
    with Path("memory.json").open("x") as f:
        json.dump(table,f,indent=2)
        f.write("\n")


def evaluate():
    params = parameters()
    memory = json.loads(Path("memory.json").read_text())
    seeds = range(1201,1231)
    cases = [c for c in CASES if c!="swapped"]+list(EXTRA)
    previous = set(CASES)
    if previous.intersection(EXTRA):
        raise ValueError("Duplicate case")
    CASES.update(EXTRA)
    with Path("inhibition_depth.tsv").open("x",newline="") as f:
        writer = None
        for case in cases:
            x,y,b,xt,_,mu,weak = batch(seeds,case)
            for stage in STAGES:
                name = stage.split("_")[0]
                scale = memory[name]["chosen"] if stage.endswith("_memory") else 0.
                states,_ = unroll(x,y,b,name,params.get(name),steps=64,memory=scale)
                for t in (8,64):
                    w,a = states[:,t,0],states[:,t,1]
                    parts = components(xt,b,w,a)
                    errs = np.mean((parts.sum(2)-mu)**2,axis=(1,2))
                    weak_errs = np.mean((parts[:,:,1]-weak)**2,axis=(1,2))
                    for i,seed in enumerate(seeds):
                        track = states[i,:t+1,:,1]
                        row = dict(seed=seed,case=case,mode=stage,depth=t,
                                   mse=errs[i],weak_mse=weak_errs[i],centre=w[i,1],
                                   amplitude=a[i,1],max_inward=1.-track[:,0].min(),
                                   min_amp=track[:,1].min(),crossed=int(track[:,0].min()<.5),
                                   faded=int(track[:,1].min()<.5))
                        if writer is None:
                            writer = csv.DictWriter(f,row.keys(),delimiter="\t",lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
            print(case,flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["--calibrate"]:
        calibrate()
    elif sys.argv[1:]:
        raise SystemExit("Only --calibrate or no arguments supported")
    else:
        evaluate()
