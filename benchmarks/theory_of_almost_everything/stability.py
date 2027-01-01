"""Repeated partition sensitivity. No test-set reselection."""
import sys
from pathlib import Path
import numpy as np
from measurements import data,TARGET,split
from search import train_director,decide,write
from codec_physics import decode,rms


def run(path):
    d,_=train_director()
    scores=[]
    for s in TARGET:
        v,a,y,g,ref,scale,*_=data(s)
        for seed in range(91201,91225):
            tr,va,te=split(g,seed)
            frozen,_,_=decide(d,v,a,scale,tr,va,y[tr],y[va])
            for row in frozen:
                err=rms(decode(bytes.fromhex(row["program"]),v,a,scale)[te]-y[te])
                row.pop("values")
                scores.append(dict(species=s,seed=seed,n_train=tr.sum(),n_val=va.sum(),
                    n_test=te.sum(),test_rmse=err,success=int(row["val_ok"] and err<=row["e"]),**row))
        print(s,flush=True)
    write(path/"stability.tsv",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]))
