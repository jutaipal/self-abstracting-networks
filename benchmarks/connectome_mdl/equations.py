"""Print the shared expressions and residual inputs for named receivers."""
import argparse
from pathlib import Path
import numpy as np

from packet import decode


def scaled(g, symbol):
    return symbol if g==1 else f"{g}*{symbol}"


def equations(model, names):
    ids = model.ids
    wanted = set(map(ids.index, names)) if names else set(range(len(ids)))
    rows = {j:[] for j in sorted(wanted)}
    ratios = model.coefficients()
    residual = model.residual.T if model.transposed else model.residual
    for t,(i,k,r,js,gs) in enumerate(model.factors):
        pair = [(i,ratios[r][0]),(k,ratios[r][1])]
        group = list(zip(js,gs,strict=True))
        ins,outs = (group,pair) if model.transposed else (pair,group)
        if any(j in wanted for j,_ in outs):
            yield f"f{t} = "+" + ".join(scaled(v,f"x[{ids[a]}]") for a,v in ins)
            for j,g in outs:
                if j in wanted:
                    rows[j].append(scaled(g,f"f{t}"))
    for j,terms in rows.items():
        terms.extend(scaled(residual[i,j],f"x[{ids[i]}]") for i in np.flatnonzero(residual[:,j]))
        yield f"y[{ids[j]}] = "+(" + ".join(terms) or "0")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("packet",type=Path)
    ap.add_argument("receivers",nargs="*")
    args = ap.parse_args()
    for line in equations(decode(args.packet.read_bytes()),args.receivers):
        print(line)
