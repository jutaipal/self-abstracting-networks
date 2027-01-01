"""Read back all expressions from disk, including isolated neurons and self edges."""
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json

import numpy as np

from packet import decode
from sources import load
from translate import recover


def verify(folder,dest):
    for name in ("worm","fly","gap","all"):
        ids,w = load(folder,name)
        assert tuple((dest/f"{name}_ports.txt").read_text().splitlines()) == ids
        for tag in ("neutral","mixed","selected"):
            model = decode((dest/f"{name}_{tag}.cgm").read_bytes())
            assert model.ids == ids
            np.testing.assert_array_equal(model.adjacency(),w)
            if tag=="selected":
                selected = json.loads((dest/f"{name}_combined.json").read_text())["winner"]
                assert len(model.factors)==selected["count"]
        for suffix,report,field in (("","translation","mixed"),("_compact","combined","audit")):
            obj = json.loads((dest/f"{name}_{report}.json").read_text())[field]
            data = gzip.decompress((dest/f"{name}{suffix}.math.gz").read_bytes())
            assert sha256(data).hexdigest()==obj["expression_sha256"]
            np.testing.assert_array_equal(recover(data.decode("ascii"),len(w)),w)
        print(name,len(w),w.size,"coefficients exact in both text exports and all three packets")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--write-selected",action="store_true")
    args = ap.parse_args()
    if args.write_selected:
        from search import search,select
        for name in ("worm","fly","gap","all"):
            ids,w = load(args.folder,name)
            winner = json.loads((args.dest/f"{name}_combined.json").read_text())["winner"]
            path,k = select(search(w),winner["source_price"])
            assert path.transposed == winner["transpose"] and k==winner["count"]
            (args.dest/f"{name}_selected.cgm").write_bytes(path.serialize(w,ids,k))
    verify(args.folder,args.dest)
