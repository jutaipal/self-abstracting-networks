"""Post hoc misspecification stress. Never used in training or proposal search."""
import json
import numpy as np
from pilot import table, OUT
from check import rows, factor, f

panels = {r["id"]:r for r in rows("panels.tsv")}
designs = {r["id"]:r["design"] for r in json.loads((OUT/"designs.json").read_text())}
output = []
for row in rows("worlds.tsv"):
    token = row["id"]
    p = panels[token]
    a = designs[token]
    assert a is not None
    ids = list(map(int,p["true"].split(",")))
    point = np.array([a["settings"]])
    b = factor(row["function"],point[:,1:],ids)[0]
    original = int(row["chosen"])
    # Both monotone distortions map 0 to 0 and 1 to 1. The second is
    # deliberately constructed after design to fix the selected setting too.
    for label in ("curved","adversarial"):
        def distort(t):
            shift = .5*t*(1-t)
            return t+shift*(1 if label=="curved" else (t-b))
        def calc(t):
            q = distort(t)
            if row["gate"]=="before":
                return f(p["family"],point[0,0]*q)
            return q*f(p["family"],point[0,0])
        y = calc(b)
        candidates = np.flatnonzero(abs(np.array(a["predictions"])-y)<=a["radius"])
        assert len(candidates)<=1
        if label=="adversarial":
            assert len(candidates)==1 and candidates[0]==original
        grid = np.linspace(0,1,301)
        # At least one actuator can realise any effective setting t in this
        # grid by setting the other input, if present, to one.
        baseline = (f(p["family"],point[0,0]*grid) if row["gate"]=="before"
                    else grid*f(p["family"],point[0,0]))
        miss = float(max(abs(calc(grid)-baseline)))
        assert miss>1e-9
        output.append(dict(id=token, op=row["function"], gate=row["gate"], case=label,
                           noiseless=float(y), accepted=int(len(candidates)),
                           selected=int(candidates[0]) if len(candidates) else "",
                           max_deviation_from_original=miss))
table("stress.tsv",output)
