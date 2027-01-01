"""Select only from model predictions. Freeze before simulating any outcomes."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from instrument import Search,EPS,generate,controls,code,intervals

def main():
    report = {}
    for name,modes,depth in (("static",(),0),("no_push",("probe","coast"),2),
                             ("no_probe",("push","coast"),2),("depth2",("probe","push","coast"),2),
                             ("complete",("probe","push","coast"),3)):
        labels,probes = generate(modes,depth)
        design = Search.design(labels,probes,radius=EPS)
        group = [probes[i] for i in design.indices]
        info = dict(**asdict(design),radius=EPS,settings=[controls(p) for p in group],
                  codes=[code(p) for p in group])
        report[name] = info
        print(name,info,flush=True)
        if name=="complete":
            info["bounds"] = [dict(word=p.word,sensor=p.sensor,lo=p.low.tolist(),hi=p.high.tolist())
                              for p in group]
    report["gain_intervals"] = intervals()
    Path("out/design.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
