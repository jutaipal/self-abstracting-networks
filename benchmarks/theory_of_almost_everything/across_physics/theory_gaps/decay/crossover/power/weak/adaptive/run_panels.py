"""Case-matched comparison with the sealed 181 misses and a new seed panel."""
import csv
from pathlib import Path
import sys
import numpy as np

from bench import (POWER, fresh, PeelerComparison, panels, catalog, transfers,
                   stress, simulate, performance, designs, evidence, label)
from peel_full import propose
from san.hasa.innovation_response import decide_innovations
from san.hasa.peeler_response import CrossingPeelers, combine

ROOT = POWER/"weak"
SITES = ("FRME","GALL2","ISCA")
FIELDS = ("site cohort seed truth amp kind baseline raw fixed fixed_strict adaptive adaptive_strict "
          "combined strict fixed_union mean16 repeat_union gain new_gain repeated_gain "
          "orders p_site p_detector serial_site serial_detector").split()


def draw(p,key,seed):
    cohort,_,truth,amp,kind = key
    if cohort=="paired":
        return simulate(p,truth,amp,seed)
    z = stress(p,kind,seed)
    if cohort=="control":
        return z
    assert cohort=="joint" and truth=="both"
    a,b = amp*(-1)**(seed%2),amp*(-1)**((seed//2)%2)
    return [(s,d,x,y+(a*(1-2*s)+b*(1-2*d))*x/np.std(p[0][2])) for s,d,x,y in z]


def average(p,key,data):
    # Preserve the sign pattern (last two seed bits). No other intervention's
    # data enters the average. The final target split is never resimulated here.
    total = [y.copy() for *_,y in data[:3]]
    for j in range(1,16):
        z = draw(p[:3],key,key[1]+j*1000000)
        for dest,part in zip(total,z,strict=True):
            dest += part[-1]
    return [(s,d,x,r/16) for (s,d,x,_),r in zip(data[:3],total,strict=True)]


def recorded(site):
    with (ROOT/(site+"_fresh.tsv")).open() as prior,(ROOT/"peeler.tsv").open() as raw:
        peeler = (r for r in csv.DictReader(raw,delimiter="\t") if r["site"]==site)
        for a,b in zip(csv.DictReader(prior,delimiter="\t"),peeler,strict=True):
            assert all(a[k]==b[k] for k in ("site","cohort","seed","truth","amp","kind","primary"))
            yield a,b["native"]


def scenarios(p,i,version):
    site = SITES[i]
    for (key,data,_,_),(r,native) in zip(fresh(p,i),recorded(site),strict=True):
        assert key==(r["cohort"],int(r["seed"]),r["truth"],float(r["amp"]),r["kind"])
        if version=="archive":
            assert all(np.array_equal(a[-1],b[-1]) for a,b in zip(data,draw(p,key,key[1]),strict=True))
            yield key,data,r["primary"],native,float(r["gain"])
        else:
            assert version=="fresh"
            key = (key[0],key[1]+200000,*key[2:])
            yield key,draw(p,key,key[1]),None,None,None


def run(site,p,version):
    engine = CrossingPeelers(p[:3])
    raw_peeler = PeelerComparison(p[0],evidence(p[:3]))
    with open(f"{site}_{version}.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(FIELDS)
        for n,(key,data,base,native,old_gain) in enumerate(scenarios(p,SITES.index(site),version),1):
            dev = data[:3]
            if base is None:
                base,info,coef = decide_innovations(*dev)
                native = label(propose(raw_peeler,dev,info["contrasts"]))
            else:
                coef = {k:np.linalg.lstsq(mat,dev[0][-1],rcond=None)[0] for k,mat in designs(dev[0],2).items()}
            calls,diag = engine.evaluate(dev)
            full = combine(base,calls["adaptive"])
            strict = combine(base,calls["adaptive_strict"])
            fixed = combine(base,calls["fixed"])
            mean = average(p,key,data)
            extra = engine.evaluate(mean,("adaptive",))[0]["adaptive"]
            repeated = combine(full,extra)
            # Held-tail risks for the original training fits. No refitting on repeats.
            score = {k:performance(data[3],coef,k) for k in sorted({base,full,repeated})}
            if old_gain is not None:
                assert abs(old_gain-score[base])<1e-10
            stats = [diag["adaptive"][k] for k in ("source","detector")]
            orders = "/".join("".join(map(str,d["orders"])) for d in stats)
            ps = [format(d[k],".8g") for k in ("p","residual_p") for d in stats]
            w.writerow([site,*key,base,native,calls["fixed"],calls["fixed_strict"],calls["adaptive"],
                        calls["adaptive_strict"],full,strict,fixed,extra,repeated,
                        score[base],score[full],score[repeated],orders,*ps])
            if n%256==0 or n==1088:
                f.flush()
                print(site,version,n,flush=True)
        assert n==1088


def main():
    reg,frames = catalog()
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        assert site==SITES[i]
        if len(sys.argv)>1 and site not in sys.argv[1:]:
            continue
        p = panels([frames[k] for k in keys],"concurrent")
        for version in ("archive","fresh"):
            run(site,p,version)


if __name__=="__main__":
    main()
