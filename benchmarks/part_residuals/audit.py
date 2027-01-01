"""Independent file replay, a full product control, and paired accounting."""
from pathlib import Path
import json
import struct
import sys
import numpy as np
from san.hasa import part_rule,part_sparse,logit_stream
from .panels import GROUPS,panel,observe,store,read,sha
from .score import score,codes
from .calibrate import select
from .archive import compiler,conditional,tails,stats


def parts(blob):
    result = []
    for _ in range(2):
        n, = struct.unpack_from("<I",blob)
        result.append(logit_stream.decode(blob[4:4+n]))
        blob = blob[4+n:]
    if blob:
        raise ValueError("unexpected part data")
    return np.stack(result,axis=2)


def joint_prediction(p,a,b,t):
    key = [("*",0,1)]
    if t=="quadratic":
        key += [("*",("-",0,1),("-",0,1))]
    rule,info = select(a,b,key,2)
    return part_rule.predict(rule,p),rule,info


def run(out):
    put = compiler()
    prices = json.loads((out/"costs.json").read_text())
    reports = {}
    for group in GROUPS:
        acc = prices[group]["splits"]["centre"]["costs"]
        p = parts((out/(group+"_parts.bin")).read_bytes())
        direct = logit_stream.decode((out/(group+"_direct.bin")).read_bytes())
        models,data = panel(group)
        x,lab = data[-1]
        a,b = [observe(models,z,"centre") for z,_ in data[:2]]
        teacher = np.stack([m.logits(x) for m in models])
        assert direct.tobytes()==teacher.tobytes()
        assert p.tobytes()==observe(models,x,"centre")[0].tobytes()
        charges,tests = {},{}
        for k in (*acc,"sparse"):
            stream = (out/(group+"_"+k+".bin")).read_bytes()
            fn = part_sparse.restore if k=="sparse" else part_rule.restore
            restored = fn(stream,p)
            if restored.tobytes()!=direct.tobytes():
                raise ValueError("archive mismatch")
            tests[k] = sha(restored.tobytes())
        # Additional full-readout controls. Same numeric fitter and entropy stream.
        inputs = {k:part_rule.predict(rule,p) for k,(rule,s) in codes(out,group,"centre").items()}
        for name in ("product","quadratic"):
            guess,rule,info = joint_prediction(p,a,b,name)
            inputs[name] = guess
            blob = conditional(put,p,direct,rule,info["scale"],tails(direct))
            assert part_rule.restore(blob,p).tobytes()==teacher.tobytes()
            charges[name] = dict(**stats(blob,acc["writer"]["reader"]),fit=info)
        m = score(inputs,direct,lab)
        # How many new images would it take at this marginal byte rate?
        overhead = acc["writer"]["calibration"]-acc["linear"]["calibration"]
        benefit = acc["linear"]["corrections"]-acc["writer"]["corrections"]
        crossover = None if benefit<=0 else (overhead*len(x))//benefit+1
        records = read(out/(group+".json.gz"))["trials"]["centre"]["models"]
        lower = sum(d["writer"]["mse"]<d["linear"]["mse"] for d in records)
        reports[group] = dict(hashes=tests,control_cost=charges,summary=m,
                                lower=lower,overhead=overhead,benefit=benefit,crossover=crossover)
        print(group,[(k,round(m[k]["skill"],4),m[k]["changed"],charges[k]["total"])
                     for k in ("product","quadratic")],lower,overhead,benefit,crossover)
    store(out/"audit.json",reports)


if __name__=="__main__":
    run(Path(sys.argv[1]))
