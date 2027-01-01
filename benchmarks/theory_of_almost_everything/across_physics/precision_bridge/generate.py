"""Build exact-input examples. The solver receives only the rounded tables."""
from pathlib import Path
import csv
import gzip
import io
import numpy as np
from mpmath import mp

SEEDS = (74101, 74102, 74103)
OUT = Path("out")


def save(name, rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = f.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(b, mtime=0) if name.endswith(".gz") else b)


def build():
    mp.dps = 80
    records = []
    check = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        seen = {"x": set(), "z": set()}

        def sample(axis, n, a, b):
            # Exact, distinct dyadic coordinates, representable even in binary64.
            coords = []
            while len(coords) < n:
                i = int(rng.integers(int(a * 2**24), int(b * 2**24)))
                if i not in seen[axis]:
                    seen[axis].add(i)
                    coords.append(mp.mpf(i) / 2**24)
            return coords

        def record(block, role, x, z):
            # Relative evolution of a balanced two-level state followed by
            # readout along the original superposition axis. Signed population.
            rate = mp.exp(mp.log(z)/2)
            def contrast(t):
                return 2*abs((1+mp.exp(-mp.j*x*t))/2)**2-1
            y = rate if role == "G" else contrast(rate)
            alt = contrast(1+mp.mpf("1.01")*(rate-1)) if role == "C" else y
            y2 = mp.sqrt(z) if role == "G" else mp.cos(x*mp.sqrt(z))
            alt2 = mp.cos(x*(101*mp.sqrt(z)-1)/100) if role == "C" else y2
            assert max(abs(y-y2), abs(alt-alt2)) < mp.mpf("1e-74")
            s = lambda a: mp.nstr(a, 50)
            records.append(dict(seed=seed, block=block, role=role, x=s(x),
                                z=s(z), y=s(y), changed=s(alt)))

        for block, n, m, k, xr, zr in [
                ("fit", 96, 32, 8, (0.1, 10), (0.25, 1)),
                ("select", 32, 12, 5, (0.1, 10), (0.25, 1)),
                ("test", 48, 20, 6, (0.1, 10), (0.25, 1)),
                ("far", 48, 20, 6, (10, 16), (0.08, 0.25))]:
            for x in sample("x", n, *xr):
                record(block, "Q", x, mp.mpf(1))
            for z in sample("z", n, *zr):
                record(block, "G", mp.mpf(0), z)
            zgrid = sample("z", k, *zr)
            for x in sample("x", m, *xr):
                for z in zgrid:
                    record(block, "C", x, z)
            check.append(dict(seed=seed, block=block, Q=n, G=n, C=m*k,
                              phase_groups=m, metric_groups=k))
    save("signals.tsv.gz", records)
    save("blocks.tsv", check)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build()
