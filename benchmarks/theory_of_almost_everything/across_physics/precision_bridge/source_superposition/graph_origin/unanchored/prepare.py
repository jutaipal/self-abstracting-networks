"""Only the four scalar-compatible parameter pairs pass to the design sandbox."""
import csv
from pathlib import Path

sets = {}
with open("../out/without_phase.tsv") as f:
    for r in csv.DictReader(f,delimiter="\t"):
        if r["world"]=="primary":
            sets.setdefault(r["seed"],set()).add((float(r["scale"]),{"cos":1,"double":2}[r["readout"]]))
assert len(sets)==8 and len({frozenset(s) for s in sets.values()})==1
members = sorted(next(iter(sets.values())))
assert len(members)==4
Path("candidates.tsv").write_text("scale\tharmonic\n"+"".join(f"{s}\t{n}\n" for s,n in members))
