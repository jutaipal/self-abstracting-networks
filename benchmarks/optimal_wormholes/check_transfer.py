"""Offline audit. Latent reference enters after compression and decoding."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np
from check_wave0 import oracle
from check_entry import save
from check_stopping import load


def read_wave(lines):
    for line in lines:
        fields = line.split("\t")
        data = np.array([[int(y) for y in x.split(",")] for x in fields[-3:]])
        assert data.shape==(3,256)
        yield fields[:-3],data


def main(out):
    truth={}
    for r in json.loads((out/"calibration.json").read_text()):
        with np.load(out/"raw"/f'{r["seed"]}-reference.npz',allow_pickle=False) as z:
            x=z["truth"]
            h=sha256(repr((x.shape,x.dtype.str)).encode()+x.tobytes()).hexdigest()
            assert h==r["truth_sha256"]
            for i,block in enumerate(x):
                truth[f'{r["seed"]}-{i}']=block.astype(int)
    before={name:arr for (name,_),arr in read_wave((out/"blocks.tsv").read_text().splitlines())
            if name.endswith("_sc")}
    original={r["case"]:r["result"] for r in load(out/"decisions.tsv") if r["case"].endswith("_sc")}
    assert len(original)==len(before)==72
    results=[]
    seen=set()
    for (name,err,price,paid),ys in read_wave((out/"decoded.tsv").read_text().splitlines()):
        e,total,fee=map(int,(err,price,paid))
        assert (name,e) not in seen and name in before and e in (0,1)
        seen.add((name,e))
        block=before[name]
        target=truth[name.split("_")[0]]
        plan,all_models,shared=oracle(block,e,2048)
        optimum=min(2*t[0]+t[1] for t in all_models if plan+t[1]<=2048)
        if e==1:
            assert int(original[name].split("/")[-1])==total
        assert fee in (10,19)
        if fee==19:
            assert shared is not None and 2*shared[0]+shared[1]==total-fee
        c=np.abs(block-target)
        d=np.abs(ys-block)
        joint=np.abs(ys-target)
        assert d.max()<=e and np.all(joint<=c+e)
        results.append(dict(case=name,e=e,c=int(c.max()),observed=int(d.max()),reference=int(joint.max()),
                         outside=int(np.sum(joint>1)),sse=int(np.sum(joint**2)),bits=total/2,
                         buy=int(fee==19),model_gap=(total-fee-optimum)/2))
    assert len(seen)==2*len(before)
    save(out/"transfer.tsv",results)
    for e in (1,0):
        rows=[r for r in results if r["e"]==e]
        print("codec e",e,"blocks",len(rows),"buys",sum(r["buy"] for r in rows),
              "mean bits",round(float(np.mean([r["bits"] for r in rows])),6),
              "above model optimum",sum(r["model_gap"]>0 for r in rows))
        print("max cal / codec / reference",*(max(r[k] for r in rows) for k in ("c","observed","reference")))
        print("reference error > 1, blocks",sum(r["reference"]>1 for r in rows),
              "values",sum(r["outside"] for r in rows),"of",768*len(rows),
              "RMSE",round(float(np.sqrt(sum(r["sse"] for r in rows)/(768*len(rows)))),6))


if __name__=="__main__":
    main(Path(sys.argv[1]))
