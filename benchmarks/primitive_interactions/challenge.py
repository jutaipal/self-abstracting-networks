"""Small independent-noise check of a frozen union on the same IRON designs."""
import csv
from run_panels import (SITES, panels, catalog, transfers, draw, PeelerComparison, propose,
                        label, evidence, decide_innovations, CrossingPeelers, performance, combine)
from experiment import NOISE


def cases(i):
    for j in range(16):
        seed = 810000+1000*i+j
        yield "paired",seed,"common",0.,"gaussian"
        for a in (.15,.55):
            for truth in ("source","detector","both"):
                yield "paired",seed,truth,a,"gaussian"
    for k,kind in enumerate(NOISE):
        for j in range(16):
            seed = 830000+10000*i+1000*k+j
            yield "control",seed,"common",0.,kind
            if kind in ("ar85","ar97"):
                for a in (.15,.55):
                    yield "joint",seed,"both",a,kind


def main():
    reg,frames = catalog()
    with open("challenge.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("site cohort seed truth amp kind baseline raw fixed adaptive combined gain union_gain".split())
        for i,keys in enumerate(transfers(reg,frames)):
            site = keys[0][0]
            assert site==SITES[i]
            p = panels([frames[k] for k in keys],"concurrent")
            engine = CrossingPeelers(p[:3])
            native = PeelerComparison(p[0],evidence(p[:3]))
            for key in cases(i):
                parts = draw(p,key,key[1])
                dev = parts[:3]
                base,info,beta = decide_innovations(*dev)
                raw = label(propose(native,dev,info["contrasts"]))
                calls,_ = engine.evaluate(dev)
                prior = combine(base,calls["adaptive"])
                full = combine(prior,calls["fixed"])
                w.writerow([site,*key,base,raw,calls["fixed"],calls["adaptive"],prior,
                            performance(parts[3],beta,prior),performance(parts[3],beta,full)])
            f.flush()
            print(site,flush=True)


if __name__=="__main__":
    main()
