"""Reconstruct the selected graphs from decision indices and verify their hashes."""
from pathlib import Path
import gzip
import io
import json
import sys
import zipfile

import numpy as np

from benchmarks.float_primitives.pilot import sha,store
from benchmarks.neural_graph.pilot import rate
from benchmarks.primitive_transfer.pilot import check
from san.hasa import (FrozenExpressions,HiddenOrder,TransferSession,Vocabulary,
                      fixed_grid,learn_vocabulary,literal_pairs)
from .study import ROOT, DONORS,TARGETS,Panel,blocks,verify,PENALTY_GRID,SCHEDULES,SEEDS


def run(out,dest):
    dest.mkdir(exist_ok=True,parents=True)
    panel = Panel()
    maps = json.loads((out/"maps.json").read_text())
    decisions = json.loads(gzip.decompress((out/"plans.json.gz").read_bytes()))
    vocab = {k:Vocabulary(row["slopes"],tuple(row["sizes"])) for k,row in decisions["books"].items()}
    grammar = FrozenExpressions(panel.donors,vocab["aligned"])
    plans,scores,payloads = {},{},{}
    for key,entries in decisions["decisions"].items():
        net = panel.net[int(key)]
        match = HiddenOrder.decode(bytes.fromhex(maps[key]["order_hex"]),(96,64))
        if match!=panel.maps[int(key)]:
            raise ArithmeticError("matching changed")
        fresh = learn_vocabulary([match.apply(net)])
        programs,blobs = {},{}
        for name,info in entries.items():
            arm,e = name.rsplit("_",1)
            p = None if arm=="original" else match
            if arm=="probe_null":
                p = panel.permuted(int(key),SEEDS[0])
            v = vocab.get(arm,vocab["aligned"])
            if arm=="grid":
                v = fixed_grid()
            if arm=="fresh":
                v = fresh
            i = info["selected"]["index"]
            if i<0:
                g,p = literal_pairs(net),None
            else:
                path,depth = divmod(i,1 if arm=="flat" else 4)
                session = TransferSession(p.apply(net) if p else net,v,
                          grammar=grammar if arm=="strict" else None)
                prices = SCHEDULES.get(arm,(1.,))
                for j in range(depth+1):
                    g = session.advance(prices[j%len(prices)],PENALTY_GRID[path])
            digest = info["sha"]
            program,b = verify(net,g,p,info)
            if sha(b)!=digest:
                raise ArithmeticError("reconstructed model changed")
            programs[name] = program
            if e=="0.005" and arm in ("aligned","weight_null","probe_null","cycle","strict"):
                blobs[arm+".bin"] = b
        plans[key],payloads[key] = programs,blobs
    x,y = blocks()[0]["test"]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    for key,programs in plans.items():
        scores[key] = {}
        raw = dict(labels=y)
        for split,X in (("ordinary",x),("left",left.reshape(-1,64))):
            z = panel.net[int(key)].logits(X)
            orig = rate(y,z)
            raw[split+"_source"] = z
            a = panel.aligned[int(key)].logits(X)
            row = scores[key][split] = dict(source=orig,reorder=dict(
                changes=int(np.sum(a.argmax(1)!=z.argmax(1))),max_delta=float(abs(a-z).max())))
            for name,prog in programs.items():
                row[name],v = check(prog,X,y,z,orig)
                if name in ("aligned_0.005","original_0.005","weight_null_0.005","probe_null_0.005"):
                    raw[split+"_"+name] = v
        buf = io.BytesIO()
        np.savez_compressed(buf,**raw)
        with zipfile.ZipFile(dest/(key+".zip"),"w") as f:
            for name,b in sorted(payloads[key].items()):
                f.writestr(zipfile.ZipInfo(name),b)
            f.writestr(zipfile.ZipInfo("scores.npz"),buf.getvalue())
        print("verified",key,flush=True)
    store(dest/"scores.json.gz",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
