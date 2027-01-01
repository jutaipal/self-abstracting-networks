"""Rerun all physical assignments. Compare to both archived selectors and transfers."""
import json
from pathlib import Path

from experiment import POWER, measure
from iron import catalog,transfers
from transfer import MODES, panels, transfer
from san.hasa.stratified_response import decide_stratified


def main():
    reg,frames = catalog()
    previous = json.loads((POWER/"field.json").read_text())
    transfer_data = json.loads((POWER.parent/"results.json").read_text())
    result = {}
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        old = transfer_data[site]
        assert list(map(list,keys))==old["keys"]
        dfs = [frames[k] for k in keys]
        result[site] = {}
        for mode in MODES:
            t = transfer(dfs,mode,201900+i,old["alpha"])
            assert old["transfer"][mode]==t
            parts = panels(dfs,mode)
            call,detail,coeff = decide_stratified(*parts[:3])
            matched,checked,_,_,_,base,gain,*_ = measure(parts)
            assert matched==previous[site]["results"][mode]["new"] and checked==call
            assert old["hasa"][mode]["coeff"]=={k:v.tolist() for k,v in coeff.items()}
            result[site][mode] = dict(matched=matched,revised=call,detail=detail,selected_gain=gain,
                                     transfer_reproduced=True,prior_rmse=t["rmse"])
            print(site,mode,matched,call,[(d["route"],round(d["time_fraction"],4),
                                          d.get("serial_p")) for d in detail.values()])
    assert set(result)==set(previous)
    Path("observed.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
