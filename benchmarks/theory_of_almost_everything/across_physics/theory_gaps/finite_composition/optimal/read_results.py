"""Inspect the numerical archive, e.g. python3 read_results.py 4095."""
import base64
import csv
from pathlib import Path
import sys
import zlib
import numpy as np

out = Path(__file__).parent / "out"


def load(name, shape):
    b = "".join(p.read_text().strip() for p in sorted(out.glob(name+".*.b64")))
    return np.frombuffer(zlib.decompress(base64.b64decode(b,validate=True)),
                         dtype="<i4").reshape(shape)


def labels(mask):
    return [i for i in range(16) if mask & (1<<i)]


if __name__ == "__main__":
    k = int(sys.argv[1])
    if not 0<=k<4096:
        raise ValueError("record must be in 0..4095")
    order = list(csv.DictReader((out/"scores.tsv").read_text().splitlines(),delimiter="\t"))
    records = load("records",(len(order),4096,5))
    plans = load("plans",(4096,4))
    print("record",k,"known rows",[(k>>(3*j))&7 for j in range(4)],
          "new settings",plans[k].tolist())
    for summary, row in zip(order,records,strict=True):
        n, ties, size, feasible, choices = row[k]
        print(summary["language"],summary["B"],summary["e"],"feasible",n,labels(feasible),
              "shortest",ties,labels(choices),"bits",size)
