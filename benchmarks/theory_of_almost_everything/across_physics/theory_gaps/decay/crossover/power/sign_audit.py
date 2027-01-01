"""How many misses would reconsidering the positive sign flag alone recover?"""
import csv
from pathlib import Path
import numpy as np

from controls import simulate
from iron import catalog,transfers
from transfer import designs,panels
from san.hasa.forecast import forecast_evidence
from san.guards.kraft import kraft_selection_bits


def main():
    reg,frames = catalog()
    with Path("trace.tsv").open() as src:
        rows = list(csv.DictReader(src,delimiter="\t"))
    with Path("positive_flag.tsv").open("w") as dst:
        print("site","seed","family","gap_also","pos_n","pos_wrong","tiny_wrong","zero_x_wrong",
              "conditional_checks_pass","block_p",file=dst,sep="\t")
        for keys in transfers(reg,frames):
            name = keys[0][0]
            parts = panels([frames[k] for k in keys],"concurrent")
            for row in rows:
                fam = row["family"]
                if (row["site"]!=name or row["truth"]!=fam or row["amp"]!="0.55" or
                        "positive_effect_blindness" not in row["other_flags"]):
                    continue
                data = simulate(parts,fam,.55,int(row["seed"]))
                tr,s,c = data[:3]
                xt,xs,xc = [designs(part,2) for part in data[:3]]
                ref = "detector" if fam=="source" else "source"
                b,v = [np.linalg.lstsq(xt[k],tr[-1],rcond=None)[0] for k in (ref,"both")]
                scale = np.std(tr[-1]-xt[ref]@b)
                def residual(part,x):
                    baseline = x[ref]@b
                    return (part[-1]-baseline)/scale,(x["both"]@v-baseline)/scale
                y,p = residual(c,xc)
                sy,sp = residual(s,xs)
                diag = forecast_evidence(y,p,y-sy.mean(),sy,sp,np.full_like(sy,sy.mean()),kraft_selection_bits(4,1))
                from inspect import signature
                from san.eval.metrics import detect_overfitting_and_memorization
                cutoff = signature(detect_overfitting_and_memorization).parameters["sign_threshold"].default
                pos = y>=cutoff
                wrong = pos & (p<=0)
                assert pos.sum()>=10 and wrong.sum()>.60*pos.sum()
                print(name,row["seed"],fam,int("adaptive_val_overfit" in row["other_flags"]),
                      pos.sum(),wrong.sum(),(wrong & (abs(p)<.05)).sum(),(wrong & (c[2]==0)).sum(),
                      int(diag["passed"]),diag.get("p_sign",""),file=dst,sep="\t")


if __name__=="__main__":
    main()
