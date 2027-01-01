"""Separate data path and deterministic I/O. No learner imports."""
import csv
import gzip
import io
import json
from pathlib import Path
import mpmath as mp
import numpy as np

OUT = Path("out")
OUT.mkdir(exist_ok=True)
G = 6.67430e-11
HBAR = 6.62607015e-34/(2*np.pi)
SEEDS = range(74801,74809)


def save(path,items):
    s = io.StringIO()
    w = csv.DictWriter(s,fieldnames=items[0].keys(),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    b = s.getvalue().encode()
    (OUT/path).write_bytes(gzip.compress(b,mtime=0) if path.endswith(".gz") else b)


def read(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path,"rt") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def dump(path,d):
    (OUT/path).write_text(json.dumps(d,allow_nan=False,indent=1)+"\n")


def generate():
    records = []
    with mp.workdps(78):
        eta = mp.mpf("1e-22")
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for part,n in (("fit",64),("select",32),("outer",128)):
                data = rng.uniform(.55,1.75,size=(n,5))
                if part=="outer":
                    data[:,2] = rng.uniform(3,12,n)
                    data[:,3] = rng.uniform(.24,.5,n)
                    data[:,4] = rng.uniform(1.8,3,n)
                for i,row in enumerate(data):
                    m,M,t,r,s = map(mp.mpf,row)
                    # x = mc²t/hbar in reference units, eta = GM0/(R0 c²).
                    # Choose m0 c² T0/hbar = 1/eta. Use rest phases directly.
                    a,b = [mp.exp(-1j*m*t*mp.sqrt(1-2*eta*M/z)/eta) for z in (r,s)]
                    u = a*mp.conj(b)
                    records.append(dict(seed=seed,part=part,i=i,m=row[0],M=row[1],time=row[2],
                               r=row[3],s=row[4],real=mp.nstr(u.real,44),imag=mp.nstr(u.imag,44)))
    save("calibration.tsv.gz",records)


if __name__=="__main__":
    generate()
