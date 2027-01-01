"""Joint in-memory discovery and calibration, re-estimating the dictionary from donors.

This experiment takes the live programs straight into regression. It also
checks that fresh discovery emits the entire previously frozen program.
"""
import json
from pathlib import Path
import sys
from .dictionary import induce,CODE,Program,abstract,schema
from .calibrate import calibrate
from .panels import train_rows,store,GROUPS,sha


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    bank = {k:induce(*xy)[0] for k,xy in train_rows("donors")}
    terms = sum(bank.values(),[])
    src = schema(len(terms))
    p = Program((),tuple(terms))
    for _ in range(4):
        p,_ = abstract(p,src,CODE)
    frozen = Path(__file__).resolve().parent/"results/dictionary.json"
    original = json.loads(frozen.read_text())
    if CODE.encode(p,src)!=original["code"]:
        raise AssertionError("donor program changed")
    rows,files = {},{}
    for group in GROUPS:
        rows[group],files[group] = {},{}
        for key,(train,valid) in train_rows(group):
            options = calibrate(train,valid,bank[key])
            rows[group][key] = {k:v for k,(_,v) in options.items()}
            files[group][key] = {k:b.hex() for k,(b,_) in options.items()}
            print(group,key,{k:round(v["mse"],5) for k,(_,v) in options.items()},flush=True)
    store(out/"calibration.json",rows)
    store(out/"rules.json.gz",files)


if __name__=="__main__":
    run(Path(sys.argv[1]))
