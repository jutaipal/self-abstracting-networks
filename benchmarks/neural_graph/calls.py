"""Supplementary price intervention using frozen archives and no task labels."""
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import zipfile

import numpy as np
from sklearn.datasets import load_digits

from san.hasa import read_archive, read_sums, write_sums


PRICES = dict(equal=(1.,)*5, low=(.5,)*5, high=(1.5,)*5,
              down_first=(1.,.5,1.5,.5,1.), up_first=(1.,1.5,.5,1.5,1.))


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    locked = json.loads((root/"splits.json").read_text())["test"]
    x = load_digits().data[locked].astype(np.int64)
    shifted = np.zeros_like(x).reshape(-1,8,8)
    shifted[:,:,1:] = x.reshape(-1,8,8)[:,:,:-1]
    records, times = {}, {}
    for path in sorted(root.glob("*.zip")):
        if path.stem=="linear":
            continue
        with zipfile.ZipFile(path) as files:
            key, = [k[:-4] for k in files.namelist() if k.endswith(".sgn")]
            net = read_archive(files.read(key+".snr"))
            previous = files.read(key+".sgn")
            with np.load(io.BytesIO(files.read("logits.npz")),allow_pickle=False) as labels:
                z = np.vstack([labels[key+"_test"],labels[key+"_right"]])
        rows = records[key] = {}
        times[key] = {}
        for name,prices in PRICES.items():
            start = perf_counter_ns()
            g, trace = write_sums(net, prices=prices, pricing="calls", staged=True)
            times[key][name] = perf_counter_ns()-start
            blob = g.code()
            restored = read_sums(blob)
            dense = restored.restore()
            for a,b in zip(net.weights+net.biases,dense.weights+dense.biases):
                np.testing.assert_array_equal(a,b,strict=True)
            got = restored.logits(np.vstack([x,shifted.reshape(-1,64)]))
            if got.shape!=z.shape or got.dtype!=z.dtype or got.tobytes()!=z.tobytes():
                raise ArithmeticError("logit drift")
            if restored.code()!=blob:
                raise ArithmeticError("graph drift")
            rows[name] = dict(bytes=len(blob), adds=sum(l.additions for l in g.layers),
                              identical_primary=blob==previous, trace=trace,
                              sha256=hashlib.sha256(blob).hexdigest(),
                              matched_logit_vectors=len(z))
        print(key,[(k,r["bytes"],r["adds"]) for k,r in rows.items()],flush=True)
    for filename,data in (("calls.json",records),("calls_ns.json",times)):
        (out/filename).write_text(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
