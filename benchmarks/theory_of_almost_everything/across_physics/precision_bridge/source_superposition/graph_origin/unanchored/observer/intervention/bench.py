"""Public sensor interfaces, budgets and reproducible output helpers."""
from itertools import product
from math import gcd
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np

OUT = Path("out")
OUT.mkdir(exist_ok=True)
N = 4096
EPS = .01
BAND = .03
NORMALS = tuple(n for n in product(range(-3,4),repeat=3)
                if gcd(*n)==1 and next(x for x in n if x)>0)
TRAIN = tuple(i for i,n in enumerate(NORMALS) if max(map(abs,n))==1)
TEST = tuple(i for i in range(len(NORMALS)) if i not in TRAIN)
PAIRS = ((0,1),(0,2),(1,2))


def save(name,rows):
    data = io.StringIO()
    writer = csv.DictWriter(data,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = data.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(raw,mtime=0) if name.endswith(".gz") else raw)


def dump(name,data):
    (OUT/name).write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")


def rows(name):
    with open(OUT/name) as f:
        return list(csv.DictReader(f,delimiter="\t"))
