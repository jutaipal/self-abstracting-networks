"""Replay frozen deployment and within-assignment tests, then score new calls."""
import json
from pathlib import Path

import numpy as np

from iron import catalog,transfers
from transfer import MODES,panels,designs,evaluate,transfer,compare,mse
from san.hasa.crossed_response import decide_matched


def main():
    reg,frames = catalog()
    prev = json.loads((Path(__file__).resolve().parents[1]/"results.json").read_text())
    output = {}
    for j,keys in enumerate(transfers(reg,frames)):
        name = keys[0][0]
        old = prev[name]
        assert list(map(list,keys)) == old["keys"]
        dfs = [frames[k] for k in keys]
        results = {}
        for mode in MODES:
            parts = panels(dfs,mode)
            h = evaluate(parts)
            t = transfer(dfs,mode,201900+j,old["alpha"])
            assert json.loads(json.dumps(h)) == old["hasa"][mode]
            assert t == old["transfer"][mode]
            call,detail,coef = decide_matched(*parts[:3])
            assert {k:v.tolist() for k,v in coef.items()} == h["coeff"]
            test = parts[-1]
            s,d,x,y = test
            pred = {k:m@coef[k] for k,m in designs(test,2).items()}
            selected = call if call in pred else "common"
            gain = 1-mse(y,pred[selected])/mse(y,pred["common"])
            contrasts = {}
            for a,b in [("source","common"),("detector","common"),("both","source"),("both","detector")]:
                contrasts[a+"_vs_"+b] = compare(y,pred[b],pred[a],531200+j)
            results[mode] = dict(old=h["call"],new=call,detail=detail,selected_gain=gain,
                                  test_rmse=h["rmse"],test_contrasts=contrasts)
            print(name,mode,h["call"],call,gain,[(v["p_sign"],v["split_bits"]) for v in detail.values()])
        output[name] = dict(keys=keys,legacy_replay=True,transfer_winner=old["winner"],results=results)
    assert set(output)==set(prev)
    Path("field.json").write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
