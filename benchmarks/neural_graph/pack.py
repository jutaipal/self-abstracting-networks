"""Bundle lossless models and predictions by seed after a paired run."""
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def pack(path, out):
    out.mkdir(exist_ok=True, parents=True)
    for name in ("runtime.json", "splits.json"):
        (out/name).write_bytes((path/name).read_bytes())
    src = (path/"results.json").read_bytes()
    (out/"results.json.gz").write_bytes(gzip.compress(src, compresslevel=9, mtime=0))
    results = json.loads(src)
    groups = {}
    for key, row in results.items():
        name = ("null_" if row.get("permuted") else "")+str(row.get("seed","linear"))
        groups.setdefault(name,[]).append(key)
    with np.load(path/"logits.npz", allow_pickle=False) as raw:
        used = set()
        for name, keys in groups.items():
            arrays = {k+"_"+t:raw[k+"_"+t] for k in keys for t in ("test","right")}
            if name == "linear":
                arrays["y"] = raw["y"]
            used.update(arrays)
            z = io.BytesIO()
            np.savez_compressed(z, **arrays)
            with zipfile.ZipFile(out/(name+".zip"),"w") as output:
                output.writestr(zipfile.ZipInfo("logits.npz"), z.getvalue())
                for k in keys:
                    if k == "linear":
                        continue
                    for ext in ([".snr",".sgn"] if results[k]["ternary"] else [".snr"]):
                        filename = k+ext
                        output.writestr(zipfile.ZipInfo(filename), (path/filename).read_bytes())
        if set(raw.files) != used:
            raise ValueError("unassigned logits")


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
