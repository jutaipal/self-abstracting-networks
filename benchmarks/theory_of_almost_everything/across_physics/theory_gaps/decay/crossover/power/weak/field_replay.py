"""Reread IRON. Repeat prior transfers and record each real decision."""
import json
from pathlib import Path
import numpy as np

from bench import OLD, POWER, performance, stress
from iron import catalog, transfers
from transfer import MODES, panels, transfer
from san.hasa.innovation_response import PeelerComparison, decide_innovations, decide_from_prior, label


def record(parts):
    call,detail,coeff = decide_innovations(*parts[:3])
    st = detail["contrasts"]
    peeler = PeelerComparison(parts[0],st)
    recovery = peeler.recover(parts[:3],st)
    flags = {k:v["product"] for k,v in recovery.items()}
    native = label(flags)
    required = decide_from_prior(detail["prior"],st,proposals=flags)
    names = (call,required,native,detail["prior"])
    gains = {name:performance(parts[3],coeff,name) for name in sorted(set(names))}
    return dict(primary=call,require_peel=required,native=native,**detail,gains=gains,
                topology=peeler.geometry,recovery=recovery,rows=[len(x) for _,_,x,_ in parts]),coeff


def encode(a):
    if isinstance(a,np.generic):
        return a.item()
    raise TypeError(type(a))


def main():
    reg,frames = catalog()
    archived = json.loads((POWER.parent/"results.json").read_text())
    previous = json.loads((OLD/"audit.json").read_text())
    out = {}
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        old = archived[site]
        assert list(map(list,keys))==old["keys"]
        dfs = [frames[k] for k in keys]
        out[site] = {}
        for mode in MODES:
            t = transfer(dfs,mode,201900+i,old["alpha"])
            assert old["transfer"][mode]==t
            parts = panels(dfs,mode)
            row,coeff = record(parts)
            assert old["hasa"][mode]["coeff"]=={k:v.tolist() for k,v in coeff.items()}
            assert previous[site]["real"][mode]["augmented"]==row["prior"]
            print(site,mode,row["primary"],row["native"],row["require_peel"],t["rmse"],flush=True)
            out[site][mode] = dict(**row,transfer_reproduced=True,prior_rmse=t["rmse"])
            if site=="FRME" and mode=="concurrent":
                alarm,_ = record(stress(parts,"ar97",164049))
                Path("alarm.json").write_text(json.dumps(alarm,indent=1,default=encode,allow_nan=False)+"\n")
    assert set(out)==set(previous)
    Path("real.json").write_text(json.dumps(out,indent=1,default=encode,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
