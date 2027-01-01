"""Interleaved wall clocks, with matched checksums and two warm-up rounds."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median
import sys


def load(files):
    data=defaultdict(dict)
    for name in files:
        with Path(name).open() as f:
            for r in DictReader(f,delimiter="\t"):
                key=r["set"],int(r["round"])
                mode=int(r["mode"])
                assert mode not in data[key]
                data[key][mode]=int(r["checksum"]),int(r["ns"])/int(r["jobs"])/1000
    return data


if __name__=="__main__":
    rows=load(sys.argv[1:])
    titles=["conservative","paid","reuse","direct","output"]
    assert len(rows)==36
    print("Median microseconds per job across ten rounds after two warm-ups")
    print("set", *titles)
    for group in ("original","additional","wave"):
        for i in range(12):
            r=rows[group,i]
            assert set(r)==set(range(5))
            assert r[2][0]==r[4][0] and r[0][0]==r[3][0]
            for mode in range(5):
                assert r[mode][0]==rows[group,0][mode][0]
        print(group,*(round(median(rows[group,i][j][1] for i in range(2,12)),3)
                      for j in range(5)))
    print("Both pairs of checksums matched in every round.")
