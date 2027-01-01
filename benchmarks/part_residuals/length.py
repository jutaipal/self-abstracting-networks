"""Exploratory, correlated views test for the constant rate hypothesis."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from .panels import panel,observe,store,blocks,exchange,sha
from .archive import compiler,conditional,part_rule,tails,direct,reader,stats,source
from .score import codes,score


def triplets(group):
    d,meta = blocks() if group=="trained" else exchange()
    x,y = d["test"]
    img = x.reshape(-1,8,8)
    left = np.zeros_like(img)
    right = np.zeros_like(img)
    left[:,:,:-1] = img[:,:,1:]
    right[:,:,1:] = img[:,:,:-1]
    views = np.stack([img,left,right],axis=1).reshape(len(x),3,64)
    others = np.vstack([row[0] for k,row in d.items() if k!="test"])
    dist = cdist(views.reshape(-1,64),others).min(1).reshape(len(x),3)
    keep = dist.min(1)>10
    ids = np.array(meta["indices"]["test"])[keep]
    return views[keep].reshape(-1,64),np.repeat(y[keep],3),ids.tolist(),float(dist[keep].min())


def run(out):
    put = compiler()
    fee = len(source(reader))
    price = json.loads((out/"costs.json").read_text())
    tables = {}
    for group in ("trained","exchanged"):
        x,y,ids,dist = triplets(group)
        nets,_ = panel(group)
        p,v = observe(nets,x,"centre")
        low = tails(v)
        base = direct(put,v)
        original = stats(base,fee)
        part_cost = sum(4+len(direct(put,p[:,:,j])) for j in (0,1))
        rows,outputs = {},{}
        for k,(rule,s) in codes(out,group,"centre").items():
            if k not in ("offset","linear","writer","one"):
                continue
            outputs[k] = part_rule.predict(rule,p)
            stream = conditional(put,p,v,rule,s,low)
            back = part_rule.restore(stream,p)
            assert v.tobytes()==back.tobytes()
            rows[k] = stats(stream,fee+len(source(part_rule)))
        metrics = score(outputs,v,y)
        tables[group] = dict(num_views=len(y),ids=ids,closest=dist,direct=original,part_cost=part_cost,
             charges=rows,network=price[group]["network"]["total"],metrics=metrics,hashes=[sha(p.tobytes()),sha(v.tobytes())],
             predictions={k:z.argmax(2).tolist() for k,z in dict(outputs,intact=v).items()})
        print(group,len(y),original["total"],part_cost,{k:(r["total"],round(metrics[k]["skill"],4),
              metrics[k]["changed"]) for k,r in rows.items()},flush=True)
    store(out/"views.json.gz",tables)


if __name__=="__main__":
    run(Path(sys.argv[1]))
