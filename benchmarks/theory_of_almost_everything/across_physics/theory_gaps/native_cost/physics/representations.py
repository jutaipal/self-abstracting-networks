"""Compare decoded laws at a fixed interface. Do not equate outputs by fitting."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
G = BASE / "precision_bridge/source_superposition/graph_origin"
U = G / "unanchored"
sys.path[:0] = [str(G), str(U)]
from decoder import Reader
from read_model import decode


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def gamma(n):
    return "0"*(n.bit_length()-1)+format(n,"b")


def receiver(files):
    # Original raw UTF-8 source convention, public file order and Python/NumPy.
    parts = [f.read_bytes() for f in files]
    return sum(len(gamma(len(p)))+8*len(p) for p in parts)


def replay():
    full = json.loads((G/"out/packets.json").read_text())
    price = receiver([G/"decoder.py"])
    extended = receiver([G/"decoder.py",U/"meta_reader.py",U/"context_reader.py",U/"read_model.py"])
    assert (price, extended) == (31879,74460)
    families = defaultdict(list)
    for row in read(G/"out/lengths.tsv"):
        bits = full[row["id"]]
        assert len(bits) == int(row["total"])
        instance = tuple(row[k] for k in ("seed","full","indexed"))
        # Preserve exact syntax trees, path masks and translation, including signs.
        families[instance].append((bits,row,Reader(bits).read()))
    assert len(families) == 32 and sum(map(len,families.values())) == 576
    selected = []
    for key, items in families.items():
        assert all(obj == items[0][2] for _,_,obj in items)
        best = min(items,key=lambda it:(len(it[0]),it[0]))
        assert Reader(best[0]).read() == items[0][2]
        selected.append(dict(seed=key[0],full=key[1],indexed=key[2],
            method=best[1]["method"],schedule=best[1]["price"],
            body=len(best[0]),with_decoder=price+len(best[0]),packet=best[0]))
    # Group by recovered world and by the actual set of tasks.
    worlds = defaultdict(list)
    for row in read(U/"out/checked.tsv"):
        bits = row["packet"]
        assert len(bits) == int(row["joint_bits"])
        obj = decode(bits)
        worlds[row["world"],len(obj[0])].append((bits,row,obj))
    assert len(worlds) == 8 and sum(map(len,worlds.values())) == 332
    winners = []
    for (world,n),items in worlds.items():
        assert all(obj == items[0][2] for _,_,obj in items)
        bits,meta,obj = min(items,key=lambda it:(len(it[0]),it[0]))
        assert decode(bits) == obj
        winners.append(dict(world=world,n=n,records=len(items),source=meta["source"],
            body=len(bits),with_decoder=extended+len(bits),packet=bits))
    laws = [(BASE/"total_mdl/theory"/(tag+".bin")).read_bytes() for tag in ("joined","split")]
    differing = [i for i,(a,b) in enumerate(zip(*laws)) if a!=b]
    assert len(laws[0]) == len(laws[1]) == 425 and len(differing) == 1
    j = differing[0]
    assert laws[0][j:j+1]==b"+" and laws[1][j:j+1]==b"|"
    assert all(int.from_bytes(p[:4],"big")==421 for p in laws)
    print("Identical within each interface:",sum(map(len,families.values())),sum(map(len,worlds.values())))
    for ix in ("0","1"):
        print("indexed",ix,"median full",median(e["body"] for e in selected if e["full"]=="1" and e["indexed"]==ix))
    print("nine",[(e["world"],e["body"]) for e in winners if e["n"]==9])
    return dict(base=selected,extended=winners,joined_split_bytes=425,junction_offset=j)


if __name__ == "__main__":
    (HERE/"out").mkdir(exist_ok=True)
    (HERE/"out"/"representations.json").write_text(json.dumps(replay(),indent=1)+"\n")
