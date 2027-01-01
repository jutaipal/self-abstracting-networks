"""Post hoc sensitivity only. Do not substitute an offset fit for the primary."""
from matter import prediction,V,ACC
from tables import OUT,read,save,dump
import numpy as np


def main():
    rows = []
    for d in np.arange(56)/100:
        # Set the requested *peak* height when the mirror is no longer at apex.
        peak = ACC*max(d-26*V/ACC,0.)**2/2
        a,b,c = [prediction(z-peak,1,d,n=160) for z in (.04,.06,.09)]
        rows.append(dict(delay_abs=d,peak_shift=peak,atom4=a["excess"],atom9=c["excess"],
             small_upper4=a["small_top"],mp6=b["reference"],
             max_abs_z=max(abs((a["excess"]+.125)/.024),abs((c["excess"]+.182)/.028))))
    save("apex.tsv",rows)
    a,b = [r for r in read(OUT/"observations.tsv") if r["group"]=="atom"]
    def diff(key):
        return float(b[key])-float(a[key])
    dump("offset.json",dict(measured_change=diff("value"),nominal_change=diff("reference"),
            change_residual=diff("value")-diff("reference"),
            sd_if_independent=np.hypot(float(a["sd"]),float(b["sd"])),
            n_grid=len(rows),both_pass=sum(int(r["max_abs_z"]<=2) for r in rows)))


if __name__=="__main__":
    main()
