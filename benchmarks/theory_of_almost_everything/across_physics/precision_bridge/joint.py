"""Evaluate one typed program on arbitrary subsets of generated and observed inputs."""
from itertools import combinations
import numpy as np
from observations import read, OUT, mp, num, fmt, save
from programs import decode, unpack

# Post hoc competitor 'weak' has the same redshift slope at z=1 as 'proper'.
PHASES = ("proper","weak","flat","metric","inverse","minus1pct","plus1pct")
UNIT = dict(Boulder_Al="1e-17", JILA_Sr="1e-20", Wisconsin_Sr="1e-19", Tokyo_Sr="1e-18")


def subsets(labels):
    for k in range(1,len(labels)+1):
        yield from combinations(labels,k)


def run():
    packets = [unpack(r["packet"],3) for r in read(OUT/"packets.tsv") if r["scheme"]=="share"]
    assert len(packets)==3 and all(w==["cx","rz","q*gx"] for w in packets)
    q,g,c = packets[0]
    scores = read(OUT/"scores.tsv")
    def error(roles, method, world="normal"):
        picked = [float(r["max_abs"]) for r in scores
                  if r["roles"]==roles and r["method"]==method and r["world"]==world
                  and r["block"] in ("test","far")]
        assert len(picked)==6
        return max(picked)

    def rate(z, mode):
        gr = decode(g,num(0),z,True)
        return dict(proper=gr, weak=(1+z)/2, flat=num(1), metric=z, inverse=1/gr,
                    minus1pct=1+num(".99")*(gr-1), plus1pct=1+num("1.01")*(gr-1))[mode]

    # Frequency ratios from phase accumulation. Use a monotonic phase branch
    # centred on pi/2 and high precision because 1+2*delta rounds to 1 in float.
    def tick(z,mode):
        x = mp.pi/2
        if mode=="proper":
            observed = decode(c,x,z,True,(q,g))
        else:
            observed = decode(q,x*rate(z,mode),z,True)
        return mp.acos(observed)/x

    def weak_errors():
        import gzip, csv
        with gzip.open(OUT/"signals.tsv.gz","rt") as f:
            vals = [r for r in csv.DictReader(f,delimiter="\t")
                    if r["role"]=="C" and r["block"] in ("test","far")]
        X = np.array([[float(r[k]) for k in ("x","z","y","changed")] for r in vals])
        pred = np.cos(X[:,0]*(1+X[:,1])/2)
        return [abs(pred-X[:,j]).max() for j in (2,3)]

    weak, weak_shift = weak_errors()
    lab = read(OUT/"lab.tsv")
    burst = read(OUT/"dispersion.tsv")
    micro, groups, comparison = [], [], []
    for mode in PHASES:
        err = {"Q":error("Q","H-ASA"),"G":error("G","H-ASA"),
               "C":weak if mode=="weak" else error("C",mode)}
        shifted = weak_shift if mode=="weak" else error("C",mode,"shift")
        labs = {}
        for row in lab:
            key = row["source"]
            ref = num(row["baseline"])
            if key in UNIT:
                scale = num(UNIT[key])
                # Map the published weak-field potential proxy to a ratio
                # of metric coefficients. Second-order terms are unresolved.
                z = 1+2*scale*ref
                pred = (tick(z,mode)-1)/scale
                assert abs(pred - (rate(z,mode)-1)/scale)<num("1e-53")
            else:
                # Neutron acceleration is its own observed channel.
                pred = ref
            se = (num(row["observed"])-pred)/num(row["sigma"])
            labs[key] = abs(float(se))
            micro.append(dict(mode=mode, study=key, reference=fmt(ref), predicted=fmt(pred),
                              observed=row["observed"], residual_se=fmt(se),
                              double_rounds_to_one=int(float(z)==1) if key in UNIT else ""))
        clo = max(labs[k] for k in UNIT)
        neu = labs["Grenoble"]
        for order in (1,2):
            for beta in (0,1,-1):
                # Each dimension compared with its own specified bound.
                ratios = {}
                for r in burst:
                    if int(r["order"])!=order:
                        continue
                    tau = beta*num(r["tau_unit_planck"])
                    bound = num(r["tau_high" if beta>=0 else "tau_low"])
                    ratios[r["burst"]] = float(tau/bound)
                max_ratio = max(ratios.values())
                base = {**{k:v/1e-10 for k,v in err.items()},
                        "clocks":clo/2, "neutron":neu/2, "GRB":max_ratio}
                entries = list(subsets(list(base)))
                single = {**{"lab."+k:v/2 for k,v in labs.items()},
                          **{"burst."+k:v for k,v in ratios.items()}}
                entries += [(k,) for k in single] + [("Q","G",k) for k in single]
                entries += [("Q","G","C",k) for k in single]
                metrics = {**base, **single}
                for names in entries:
                    failed = [k for k in names if metrics[k]>1]
                    groups.append(dict(mode=mode, order=order, beta=beta, subset="|".join(names),
                                   passed=int(not failed), failed="|".join(failed),
                                   worst_fraction=max(metrics[k] for k in names)))
                comparison.append(dict(mode=mode, order=order, beta=beta,
                    quantum=err["Q"], gravity=err["G"], mixed=err["C"], shifted=shifted,
                    clock_se=clo, neutron_se=neu, burst_fraction=max_ratio,
                    observations=int(max(clo,neu)<=2 and max_ratio<=1),
                    complete=int(max(base.values())<=1)))
    save("clock_binding.tsv",micro)
    save("joint.tsv",comparison)
    save("subsets.tsv.gz",groups)


if __name__=="__main__":
    run()
