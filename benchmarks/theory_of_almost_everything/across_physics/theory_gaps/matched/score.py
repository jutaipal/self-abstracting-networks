"""Apply urH-ASA signed designs to the recorded counts and wall times."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from search import SEEDS, OUT, save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"sharing"))
from design import search as signed_search

PHASES=["pre_entries","online_entries","total_entries","pre_ns","online_ns","decode_ns",
        "target_ns","setup_ns","local_bill_ns"]


def read(path,seed):
    x=np.full((24,2,2,4,len(PHASES)),-1,dtype=np.int64)
    fingerprint=[]
    check={}
    with path.open() as f:
        for j,row in enumerate(csv.DictReader(f)):
            d={k:int(v) for k,v in row.items()}
            b=d["block"]
            assert d["seed"]==seed and (b,d["order"])==divmod(j,16)
            assert d["packet_bytes"]==16384 and d["commands"]==262144
            assert check.setdefault(b,d["checksum"])==d["checksum"]
            u,l,a,m=[d[k] for k in ["padded","large","fresh","mapped"]]
            assert set((u,l,a,m))<={0,1}
            n=[4096,131072][l]
            assert d["pre_entries"]==n*(m and not a)
            assert d["online_entries"]==n*(u or a*m)
            fingerprint.append([v for k,v in d.items() if not k.endswith("_ns")])
            d["total_entries"]=d["pre_entries"]+d["online_entries"]
            d["setup_ns"]=d["pre_ns"]+d["online_ns"]
            d["local_bill_ns"]=d["setup_ns"]+d["decode_ns"]+d["target_ns"]
            where=b,u,l,2*a+m
            assert np.all(x[where]==-1)
            x[where]=[d[key] for key in PHASES]
    assert np.all(x>=0) and len(fingerprint)==384
    return x,fingerprint


def stats(y):
    return dict(median=float(np.median(y)),positive=int(sum(y>0)),negative=int(sum(y<0)),
                ties=int(sum(y==0)),six_block_medians=np.median(y.reshape(4,6),axis=1).tolist())


def score(x,pair,cube,tag):
    # order is block, padding, size, preparation/route, field
    diff=np.einsum("bulcf,c->bulf",x,pair)
    triple=np.einsum("bucf,c->buf",x.reshape(24,2,8,len(PHASES)),cube)
    assert np.array_equal(diff[:,:,1]-diff[:,:,0],triple)
    result={}
    all_cols={}
    for j,phase in enumerate(PHASES):
        report={}
        for route,name in enumerate(["ordinary","redundant"]):
            for l,size in enumerate(["small","large"]):
                v=diff[:,route,l,j]
                all_cols[f"{phase}_{name}_{size}"]=v
                report[name+"_"+size]=stats(v)
            report[name+"_slope"]=stats(triple[:,route,j])
        adjusted=triple[:,0,j]-triple[:,1,j]
        report["adjusted"]=stats(adjusted)
        all_cols[phase+"_adjusted"]=adjusted
        result[phase]=report
    assert np.all(diff[:,0,:,1]==np.array([4096,131072]))
    assert np.all(diff[:,1,:,1]==0)
    assert np.all(diff[:,0,:,2]==0)
    np.savetxt(OUT/(tag+".csv"),np.stack(list(all_cols.values()),axis=1),
               fmt="%d",delimiter=",",header=",".join(all_cols),comments="")
    return result


def main():
    assert __debug__
    a=signed_search(2,30,1,3)
    b=signed_search(3,30,1,3)
    save("signed.json",dict(fixed_size=a,size_change=b))
    pair=np.array(a["answer"]["c"])
    cube=np.array(b["answer"]["c"])
    assert (len(pair),len(cube))==(4,8)
    base=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"measured"
    for seed in SEEDS:
        original=None
        for run in ["first","repeat"]:
            tag=f"{run}_{seed}"
            x,f=read(base/(tag+".csv"),seed)
            if original is not None: assert original==f
            original=f
            result=score(x,pair,cube,tag)
            save(tag+".json",result)
            print(tag,[(k,result[k]["adjusted"]["median"],result[k]["adjusted"]["positive"])
                       for k in ["online_ns","target_ns","local_bill_ns"]])


if __name__=="__main__":
    main()
