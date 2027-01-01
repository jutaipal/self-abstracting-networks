"""Run the frozen comparison. Keep historical and new cases separate."""
import csv
from pathlib import Path
import numpy as np

from benchmark import performance
from controls import simulate
from experiment import NOISE, POWER, trial, stress
from iron import catalog, transfers
from retention import challenges
from transfer import designs, panels
from san.hasa.stratified_response import decide_augmented
from san.hasa.innovation_response import PeelerComparison, decide_from_prior, evidence, label

OLD = POWER/"refine"
FIELDS = ("site cohort seed truth amp kind prior primary guard_only add_only native "
          "require_peel balanced prior_gain gain p_site p_serial").split()
BITS = dict(unresolved=0, source=1, detector=2, both=3)


def historical(p,site):
    with (OLD/(site+".tsv")).open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            a,b = BITS[r["matched"]],BITS[r["revised"]]
            assert a|b in (a,b)
            old,score = ("matched","matched_gain") if a|b==a else ("revised","gain")
            key = r["set"],int(r["seed"]),r["truth"],float(r["amp"]),r["kind"]
            data = trial(p,key[4],key[1],key[2],key[3],key[0])
            yield key,data,r[old],float(r[score])
    if site=="ISCA":
        with (OLD/"challenge.tsv").open() as f:
            rows = csv.DictReader(f,delimiter="\t")
            for (kind,seed,truth,data),r in zip(challenges(p),rows,strict=True):
                assert (kind,seed,truth)==(r["kind"],int(r["seed"]),r["truth"])
                yield ("challenge",seed,truth,0. if truth=="common" else .55,kind),data,r["augmented"],float(r["gain"])


def fresh(p,i):
    for rep in range(64):
        seed = 310000+1000*i+rep
        for amp in (0.,.15,.55):
            for truth in (("source","detector","both") if amp else ("common",)):
                yield ("paired",seed,truth,amp,"gaussian"),simulate(p,truth,amp,seed),None,None
    for j,kind in enumerate(NOISE):
        for rep in range(64):
            seed = 330000+10000*i+1000*j+rep
            z = stress(p,kind,seed)
            yield ("control",seed,"common",0.,kind),z,None,None
            if kind in ("ar85","ar97"):
                for amp in (.15,.55):
                    a,b = amp*(-1)**(seed%2),amp*(-1)**((seed//2)%2)
                    data = [(s,d,x,y+(a*(1-2*s)+b*(1-2*d))*x/np.std(p[0][2])) for s,d,x,y in z]
                    yield ("joint",seed,"both",amp,kind),data,None,None


def evaluate(site,peeler,key,data,prior,old_gain):
    new = prior is None
    if new:
        prior,_,coef = decide_augmented(*data[:3])
    else:
        coef = {k:np.linalg.lstsq(mat,data[0][-1],rcond=None)[0] for k,mat in designs(data[0],2).items()}
    stats = evidence(data[:3])
    primary = decide_from_prior(prior,stats)
    guard = decide_from_prior(prior,stats,additions=False)
    add = decide_from_prior(prior,stats,guard=False)
    balanced = new and key[1]%1000<12
    native,required = "skip",primary if new else "skip"
    if balanced or (new and add!=prior):
        proposals = {k:a["product"] for k,a in peeler.recover(data[:3],stats).items()}
        native = label(proposals)
        required = decide_from_prior(prior,stats,proposals=proposals)
    # No evaluation of the last split before all calls are fixed.
    baseline = performance(data[3],coef,prior)
    if not new:
        assert abs(old_gain-baseline)<1e-10, (site,key,old_gain,baseline)
    gain = baseline if primary==prior else performance(data[3],coef,primary)
    ps = [format(stats[k]["p"],".7g") for k in ("source","detector")]
    return [site,*key,prior,primary,guard,add,native,required,int(balanced),baseline,gain,*ps]


def main():
    reg,frames = catalog()
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        assert site==("FRME","GALL2","ISCA")[i]
        p = panels([frames[k] for k in keys],"concurrent")
        peeler = PeelerComparison(p[0],evidence(p[:3]))
        for name,cases in (("fresh",fresh(p,i)),("history",historical(p,site))):
            with open(f"{site}_{name}.tsv","w") as f:
                w = csv.writer(f,delimiter="\t",lineterminator="\n")
                w.writerow(FIELDS)
                for n,args in enumerate(cases,1):
                    w.writerow(evaluate(site,peeler,*args))
                    if n%256==0:
                        f.flush()
                        print(site,name,n,flush=True)
                assert n==(1088 if name=="fresh" else (4320 if site=="ISCA" else 1952))
                print(site,name,n,"done",flush=True)


if __name__=="__main__":
    main()
