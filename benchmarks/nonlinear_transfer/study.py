"""Score the frozen code and the independent, held-out digit intervention."""
from pathlib import Path
import json
import struct
import sys
import zlib

import numpy as np

from san.hasa import switch_reader, prefix_reader
from san.hasa.prefix_reader import decode_collection
from san.hasa.switch_reader import decode
from benchmarks.recipient_transfer.prepare import PANELS, models, sha, store, read, blocks, exchange
from benchmarks.residual_transfer.study import compare
from benchmarks.weighted_translation.study import BASE
from .archive import Archive
from .discover import counts, encoder, intervention

DRAWS = range(32001,32100)


def stimulus(net, x, y):
    inputs = x.astype(float)/net.divisor
    left = inputs.copy().reshape(-1,8,8)
    left[:,:,4:] = 0
    left = left.reshape(-1,64)
    right = inputs-left
    t = np.stack([np.zeros_like(inputs),right,left,inputs])
    (table,h),(second,h2) = intervention(net,t)
    add = h[1]+h[2]-h[0]
    z = net.logits(x)
    label = z.argmax(1)
    flip = np.isin(second,[6,9])
    def layer2(a):
        return np.maximum(a @ net.weights[1].astype(float)+net.biases[1],0)
    def classes(b):
        return (b @ net.weights[2].astype(float)+net.biases[2]).argmax(1)
    full = classes(h2[3])
    def check(out):
        return dict(correct=int((out==y).sum()),changed=int((out!=full).sum()),
                    lost=int(((out!=y)&(full==y)).sum()),gained=int(((out==y)&(full!=y)).sum()),
                    prediction=out.tolist())
    return dict(n=len(x),original=int((label==y).sum()),reference=check(full),
                float32_changes=int((label!=full).sum()),additive=check(classes(layer2(add))),
                clipped=check(classes(layer2(np.maximum(0,add)))),
                quiet_parity=check(classes(np.where(flip,0.,h2[3]))),
                first=np.bincount(table.ravel(),minlength=16).tolist(),
                second=np.bincount(second.ravel(),minlength=16).tolist(),
                parity_images=int(flip.any(1).sum()),
                affected_first=int((np.abs(h[3]-add)>1e-10).sum()),
                blank=classes(h2[0]).tolist(),right=classes(h2[1]).tolist(),
                left=classes(h2[2]).tolist(),labels=y.tolist())


def summary(rows):
    def sumkey(key):
        return sum(v[key] for v in rows)
    s = {k:sumkey(k) for k in ("n","original","float32_changes","parity_images","affected_first")}
    for k in ("reference","additive","clipped","quiet_parity"):
        s[k] = {f:sum(v[k][f] for v in rows) for f in ("correct","changed","lost","gained")}
    for k in ("first","second","pixel_first","pixel_second"):
        s[k] = np.sum([v[k] for v in rows],axis=0).tolist()
    return s


def cost(out):
    result = {}
    for tag,mod in [("base",prefix_reader),("extension",switch_reader)]:
        raw = Path(mod.__file__).read_bytes()
        payload = zlib.compress(raw,9)
        blob = struct.pack("<I",len(payload))+payload
        if zlib.decompress(blob[4:])!=raw:
            raise ArithmeticError("wrong source")
        (out/(tag+".bin")).write_bytes(blob)
        result[tag] = len(blob)
    return result


def bill(archive,put,arms,library,charge):
    base = len(archive.base)
    sizes = {"pooled":dict(bytes=base,full=base+charge["base"],sha=sha(archive.base))}
    base_models = decode_collection(bytes(archive.base))
    for x,y in zip(archive.models,base_models):
        compare(x,y)
    for name,a in arms.items():
        extra = library if name in ("retained","xor") else b""
        blob = archive.pack(put,a,extra)
        sizes[name]=dict(bytes=len(blob),full=len(blob)+sum(charge.values()),sha=sha(blob),
                         sign_bytes=len(blob)-base+len(archive.models)*(768-4)-20-len(extra))
    return sizes


def run(out):
    frozen = read(out/"donors.json.gz")
    library = (out/"writers.bin").read_bytes()
    choices = frozen["choices"]
    # Additional diagnostic. XOR first appears in the second hidden layer.
    xor = next(a for a in choices if tuple(a["rule"])==(2,1,2,6))
    winner = choices[frozen["best"]]
    arms = dict(linear=choices[0],joint=choices[1],retained=winner,compiled=winner,xor=xor)
    put = encoder()
    charge = cost(out)
    groups,stats,checks,allnets,allrows = {},{},{},[],[]
    for panel in PANELS:
        nets = models(BASE,panel)
        a = Archive(list(nets.values()))
        groups[panel] = bill(a,put,arms,library,charge)
        blob = a.pack(put,winner,library)
        (out/(panel+".bin")).write_bytes(blob)
        decoded = decode(blob)
        x,y = (blocks() if panel in ("original","repeat") else exchange())[0]["test"]
        shifted = np.zeros_like(x).reshape(-1,8,8)
        shifted[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
        data = {}
        for (seed,net),d in zip(nets.items(),decoded):
            verify = checks[seed] = {}
            for tag,u in [("ordinary",x),("shifted",shifted.reshape(-1,64))]:
                z = net.logits(u)
                if d.logits(u).tobytes()!=z.tobytes():
                    raise ArithmeticError("logits changed")
                verify[tag] = sha(z.tobytes())
            row = data[seed] = stimulus(d,x,y)
            pix = counts(d)
            row.update(pixel_first=pix[0].tolist(),pixel_second=pix[1].tolist())
        store(out/(panel+".json.gz"),data)
        stats[panel] = summary(list(data.values()))
        if panel!="random_labels":
            allnets.extend(nets.values())
            allrows.extend(data.values())
        print(panel, {k:v["full"] for k,v in groups[panel].items()},flush=True)
    archive = Archive(allnets)
    trained = groups["trained"] = bill(archive,put,arms,library,charge)
    stats["trained"] = summary(allrows)
    v = archive.pack(put,winner,library)
    for i,offset in enumerate(range(0,len(v),400000)):
        (out/f"collection{i}.bin").write_bytes(v[offset:offset+400000])
    nulls = []
    for seed in DRAWS:
        permuted = archive.pack(put,winner,library,seed,check=seed in (DRAWS.start,DRAWS.stop-1))
        nulls.append(dict(seed=seed,full=len(permuted)+sum(charge.values()),sha=sha(permuted)))
    p = (1+sum(v["full"]<=trained["retained"]["full"] for v in nulls))/(len(nulls)+1)
    results = dict(arms=arms,prices=groups,stimulus=stats,readers=charge,
                   library_bytes=len(library),permutations=nulls,p=p)
    store(out/"checks.json.gz",checks)
    (out/"summary.json").write_text(json.dumps(results,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("trained", {k:v["full"] for k,v in trained.items()},p,flush=True)
    print(stats["trained"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
