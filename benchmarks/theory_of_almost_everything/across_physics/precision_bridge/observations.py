"""Observations have their own units. No fake Y values from confidence limits."""
import csv
from pathlib import Path
from mpmath import mp
from scipy.integrate import quad
from generate import save, OUT

LAB = Path("../expansion/studies.tsv")
FERMI = Path("fermi.tsv")
mp.dps = 80
num = mp.mpf
fmt = lambda v: mp.nstr(v, 48)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def laboratory():
    signals, lines = [], []
    for row in read(LAB):
        meas, sd, extra, ref, rs = (num(row[k]) for k in
                    ("measured","sd_main","sd_extra","reference","ref_sd"))
        total = mp.sqrt(sd**2+extra**2+rs**2)
        # Reference potential and heights come from earlier experiment.
        # The first-order slope of the static rate gives unit response.
        signals.append(dict(source=row["study"], family=row["family"], unit=row["unit"],
                            observed=str(meas), baseline=str(ref), sigma=fmt(total),
                            residual_se=fmt((meas-ref)/total),
                            alpha=fmt(meas/ref-1), alpha_se=fmt(total/ref)))
        if row["family"] == "neutron":
            # Diagnostic only: two transitions feed the one acceleration fit.
            h = num("6.62607015e-34")
            mass = num("1.67492750056e-27")
            hb = h/(2*mp.pi)
            for j,v,s in [(3,"464.8","1.3"),(4,"649.8","1.8")]:
                gap = mp.airyaizero(1)-mp.airyaizero(j)
                pred = gap*mp.cbrt(mass*ref**2*hb**2/2)/h
                length = mp.cbrt(hb**2/(2*mass**2*ref))
                assert abs(pred-gap*length*mass*ref/h)<num("1e-70")
                lines.append(dict(transition="1-"+str(j), measured_Hz=v, sigma_Hz=s,
                                  predicted_Hz=fmt(pred), residual_se=fmt((num(v)-pred)/num(s))))
    save("lab.tsv", signals)
    save("neutron_diagnostic.tsv", lines)


def bursts():
    data = []
    # Vasileiou et al., arXiv:1305.3463 Eqs. 3 and 4, Tables I and III.
    # tau = beta * (n+1)*kappa_n / (2 H_0 E_Pl^n).
    H0 = num("73.8")/(num("3.0856775814913673e19"))  # s^-1
    E = num("1.22e19")  # GeV
    for row in read(FERMI):
        z = num(row["z"])
        for n in [1,2]:
            integrand = lambda t: (1+t)**n/mp.sqrt(num(".728")+num(".272")*(1+t)**3)
            kap = mp.quad(integrand, [0,z])
            sanity = quad(lambda t:(1+t)**n/(.728+.272*(1+t)**3)**.5,0,float(z))[0]
            assert abs(float(kap)-sanity)<1e-12
            reported = num(row["k"+str(n)])
            assert abs(kap-reported)<num(".01")
            gain = (n+1)*kap/(2*H0*E**n)
            lo,hi = [num(row[side+str(n)]) for side in ("lo","hi")]
            assert lo < 0 < hi
            data.append(dict(burst=row["burst"], order=n, kappa=fmt(kap),
                   kappa_paper=fmt(reported), tau_unit_planck=fmt(gain),
                   tau_low=fmt(lo), tau_high=fmt(hi),
                   beta_low=fmt(lo/gain), beta_high=fmt(hi/gain),
                   intrinsic_allowance_plus=fmt(max(num(0),gain-hi)),
                   intrinsic_allowance_minus=fmt(max(num(0),lo+gain))))
    save("dispersion.tsv", data)


def intersections():
    # beta_1 and beta_2 are tested as alternatives on the same photons.
    data = []
    for family in ["lab","clock","neutron","linear","quadratic"]:
        if family in ("linear","quadratic"):
            n = str(1 if family=="linear" else 2)
            vals = {r["burst"]:(num(r["beta_low"]),num(r["beta_high"]))
                    for r in read(OUT/"dispersion.tsv") if r["order"]==n}
            scales = ["CI99"]
        else:
            scales = [1, 1.5, 2, 3]
        for scale in scales:
            if scale!="CI99":
                vals = {r["source"]:(num(r["alpha"])-scale*num(r["alpha_se"]),
                                      num(r["alpha"])+scale*num(r["alpha_se"]))
                        for r in read(OUT/"lab.tsv") if family in ("lab",r["family"])}
            for drop in ["none"] + (list(vals) if len(vals)>1 else []):
                lo = max(v[0] for k,v in vals.items() if k!=drop)
                hi = min(v[1] for k,v in vals.items() if k!=drop)
                data.append(dict(family=family, limit=scale, dropped=drop,
                                 lower=fmt(lo), upper=fmt(hi), feasible=int(lo<=hi),
                                 zero=int(lo<=0<=hi), plus_one=int(lo<=1<=hi),
                                 minus_one=int(lo<=-1<=hi)))
    save("intersections.tsv",data)


if __name__=="__main__":
    laboratory()
    bursts()
    intersections()
