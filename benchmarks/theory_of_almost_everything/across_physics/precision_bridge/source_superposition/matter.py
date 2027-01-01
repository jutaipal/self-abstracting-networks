"""Weak source perturbation integrated on prescribed paths, with no lab fit."""
import json
import numpy as np
from tables import OUT,read,save,G,HBAR

M_RB = 1.44316060e-25
T = .82
V = 2*np.pi*HBAR/(780.24e-9*M_RB)
BASE = .24
MASS = 1.25
RI,RO,H = .068,.078,.030
ACC = 9.81


def quad(a,b,n):
    x,w = np.polynomial.legendre.leggauss(n)
    return (a+b)/2+x*(b-a)/2,w*(b-a)/2


def potential(z,p,n):
    # On the axis the sector angle cancels against volume normalization.
    # Exact integral over the radial coordinate for p=1. Average over height.
    if p!=1:
        raise ValueError("new radial integral required for this kernel")
    h,w = quad(-H/2,H/2,n)
    d2 = (z[...,None]-h)**2
    return (2/(np.sqrt(RO**2+d2)+np.sqrt(RI**2+d2)))@(w/H)


def prediction(rx,alpha,delay=0.,n=96,nh=12):
    # Nominal symmetric mirror, with timing perturbation shifting the
    # ballistic center's vertex while holding the mirror height fixed.
    t,w = quad(0,T,n)
    t,w = np.r_[-t,t],np.r_[w,w]
    wide = 52*V*(T-abs(t))
    narrow = wide*4/52
    upper = rx-ACC*t*t/2+ACC*t*delay-26*V*abs(t)
    lower = upper-wide
    top = np.stack((upper,lower,upper+narrow/2,upper-narrow/2,
                    lower+narrow/2,lower-narrow/2))
    z = np.stack((top,top-BASE))
    kernel = potential(z,alpha,nh)
    # Coordinate convention of the differential readout, upper arm subtracted.
    c = G*MASS*M_RB/HBAR
    arms = -c*((kernel[0]-kernel[1])@w)
    a,b,u,v,l,h = arms
    large,small_a,small_b = a-b,u-v,l-h
    mp = 52/8*(small_a+small_b)
    return dict(large=large,small_top=small_a,small_bottom=small_b,
                reference=mp,excess=large-mp)


def main():
    law = json.loads((OUT/"law.json").read_text())
    assert law["m"]==law["M"]==law["time"]==1 and law["op"]=="difference"
    rows,scan = [],[]
    for a in read("../../expansion/studies.tsv"):
        sd = np.linalg.norm([float(a[k]) for k in ("sd_main","sd_extra","ref_sd")])
        rows.append(dict(group=a["family"],study=a["study"],unit=a["unit"],value=float(a["measured"]),
                         sd=sd,reference=float(a["reference"]),source=a["source"]))
    for a in read("measured.tsv"):
        rx = float(a["Rx_m"])
        nominal = prediction(rx,law["power"])
        precise = prediction(rx,law["power"],n=160,nh=24)
        assert max(abs(x-precise[k]) for k,x in nominal.items())<1e-11
        for offset in (-.005,0.,.005):
            for delay in (-.020,0.,.020):
                r = prediction(rx+offset,law["power"],delay=delay)
                scan.append(dict(rx=rx,offset=offset,delay=delay,**r))
        rows.append(dict(group="atom",study=f"Rb_{rx:g}",unit="rad",value=float(a["difference_rad"]),
                  sd=float(a["sigma_rad"]),reference=nominal["excess"],source=a["source"]))
    save("ring.tsv",scan)
    for r in rows:
        y,sd,x = r["value"],r["sd"],r["reference"]
        lo,hi = sorted(((y-2*sd)/x,(y+2*sd)/x))
        r.update(z=(y-x)/sd,zero_z=y/sd,scale_low=lo,scale_high=hi)
    save("observations.tsv",rows)
    report = []
    for mask in range(1,8):
        groups = [k for j,k in enumerate(("clock","neutron","atom")) if mask&(1<<j)]
        sub = [r for r in rows if r["group"] in groups]
        lo,hi = max(r["scale_low"] for r in sub),min(r["scale_high"] for r in sub)
        report.append(dict(group="+".join(groups),n=len(sub),max_abs_z=max(abs(r["z"]) for r in sub),
              shared_scale_low=lo,shared_scale_high=hi,pass_at_one=int(lo<=1<=hi)))
    save("joint.tsv",report)


if __name__=="__main__":
    main()
