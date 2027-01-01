"""Semantics checks, physical sizes and an exact graph-price round trip."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path
import resource
import time
import zlib

import numpy as np

from packet import decode, header
from search import search, select, synthesize
from sources import load

PRICES = (.25, .5, .75, 1, 1.125, 1.25, 1.5, 2, 4, 2, 1, .25)


def digest(data):
    return sha256(data).hexdigest()


def examine(model, w, ids, probes):
    assert model.ids == ids
    np.testing.assert_array_equal(model.adjacency(), w)
    for probe, response in probes:
        np.testing.assert_array_equal(model.apply(probe), response)
    math = w.copy()
    math[(model.residual.T if model.transposed else model.residual)>0] = 0
    nonzero = w[w>0].astype(np.int64)
    return dict(
        edges=int(np.count_nonzero(math)), mass=int(math.sum()),
        ones=int(np.sum(math==1)), large=int(np.sum(math>=10)),
        squared_mass=int((math.astype(np.int64)**2).sum()),
        max_count=int(math.max()), graph_edges=int(np.count_nonzero(model.residual)),
        squared_total=int(nonzero@nonzero), wrong_cells=0, max_probe_error=0,
        ratio_usage=dict(sorted(Counter(str(r) for _,_,r,_,_ in model.factors).items())))


def example(model):
    if not model.factors:
        return None
    i,k,r,js,gains = max(model.factors, key=lambda f:(len(f[3]),sum(f[4])))
    return dict(pair=[model.ids[i],model.ids[k]], pair_role="outputs" if model.transposed else "inputs",
                coefficients=model.coefficients()[r],
                partners=[[model.ids[j],g] for j,g in zip(js,gains,strict=True)])


def repricing(data, price):
    model = decode(data)
    w = model.adjacency()
    path, count = select(search(w),price)
    return path.serialize(w,model.ids,count)


def run_one(name, folder, dest):
    ids, w = load(folder, name)
    started = time.monotonic()
    paths = search(w)
    ablated = search(w, True)
    rng = np.random.default_rng(270101)
    xs = [np.ones(len(w),dtype=np.int64),rng.integers(-25,26,size=len(w)),
          rng.integers(-100,101,size=len(w))]
    probes = [(x,x@w) for x in xs]
    base = int(min(path.graph[0] for path in paths))
    common = 8*len(header(ids))+2
    assert select(paths,.25)[1] == 0
    report = dict(nodes=len(w),edges=int(np.count_nonzero(w)), diagonal=int(np.trace(w)),
                  self_edges=int(np.count_nonzero(w.diagonal())), mass=int(w.sum()),
                  ones=int(np.sum(w==1)), large=int(np.sum(w>=10)),
                  matrix_sha256=digest(w.tobytes()), common_bits=common,
                  header_sha256=digest(header(ids)), graph_only_bits=base,
                  alternatives=[], prices=[], packets={})
    for path in paths:
        bank, _, wr = synthesize(path.ratios)
        report["alternatives"].append(dict(transpose=path.transposed,
            ratios=path.ratios, rules=wr.program.rules, definitions=wr.program.definitions,
            program_bits=[stage.bits for stage in wr.history], attempts=wr.history[-1].attempts,
            bank_bits=len(bank), graph_only=int(path.graph[0]), prefixes=len(path.entries)+1))
    cache = {}
    for ablation, catalog in ((False,paths), (True,ablated)):
        for weight in (PRICES if not ablation else (1,2)):
            path, count = select(catalog,weight)
            key = f"{'equal' if ablation else 'full'}-{int(path.transposed)}-{count}"
            if key not in cache:
                packet = path.serialize(w,ids,count)
                m = decode(packet)
                check = examine(m,w,ids,probes)
                assert check["edges"] == 2*path.entries[:count,4].sum()
                check.update(sha256=digest(packet), nbytes=len(packet), example=example(m))
                cache[key] = packet
                report["packets"][key] = check
            row = dict(weight=weight,equal_only=ablation,key=key,transposed=path.transposed,
                       terms=count,graph=int(path.graph[count]),math=int(path.math[count]))
            row["saved_bits"] = base-row["graph"]-row["math"]
            row["edges"] = report["packets"][key]["edges"]
            row["bytes"] = len(cache[key])
            assert row["bytes"] == (common+row["graph"]+row["math"]+7)//8
            report["prices"].append(row)
    def at(price):
        return cache[next(s["key"] for s in report["prices"] if s["weight"]==price)]
    for weight, tag in ((1,"neutral"), (2,"mixed")):
        (dest/f"{name}_{tag}.cgm").write_bytes(at(weight))
    # Warm transitions take only prior bytes. A cold conversion is the comparator.
    data = at(.25)
    for price in (1,2,1,.25):
        data = repricing(data,price)
        assert data == at(price)
    report["bytes_replay"] = [.25,1,2,1,.25]
    report["other_bytes"] = {
        "lzma_dense_with_header": len(header(ids))+min(len(lzma.compress(a.tobytes(),preset=3))
                                                       for a in (w,w.T))+1,
        "zlib_dense_with_header": len(header(ids))+min(len(zlib.compress(a.tobytes(),9))
                                                       for a in (w,w.T))+1,
        "zlib_graph_packet":len(zlib.compress(at(.25),9)),
        "zlib_neutral_packet":len(zlib.compress(at(1),9)),
        "zlib_mixed_packet":len(zlib.compress(at(2),9))}
    (dest/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(name, round(time.monotonic()-started,2),"seconds after load",
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "KiB peak so far",
          report["other_bytes"],flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    for name in ("worm","gap","fly","all"):
        run_one(name,args.folder,args.dest)
