"""Finite common, two-module and single conditional encodings of laboratory summaries."""
from pathlib import Path
import csv
import math
import json
import numpy as np
from scipy.special import ai_zeros

ROOT=Path(__file__).resolve().parent
TOL=(1.,1.5,2.,3.)
SEED=120701


def responses():
    with (ROOT/"studies.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    observed,main,extra,reference,refsd=(np.array([float(d[k]) for d in rows])
        for k in ("measured","sd_main","sd_extra","reference","ref_sd"))
    np.testing.assert_allclose(reference[1],9.80*.33/299792458**2*1e17)
    # Residual uncertainty in units of a fixed reference. Model at k=1
    # sets the uncertainty contribution of the separate reference measurement.
    sigma=np.sqrt(main**2+extra**2+refsd**2)/reference
    return rows,observed/reference,sigma


def lower(x,s):
    """All intervals intersect iff every pair does. Works for simulated rows too."""
    return np.maximum.reduce([abs(x[...,i]-x[...,j])/(s[i]+s[j])
        for i in range(len(s)) for j in range(i+1)])


def optimal(x,s,e):
    # The exact decimal alphabet is 1 + m*10^-p, p=1..6, |m|<=10^(p-1).
    if np.max(np.abs(x-1)/s)<=e:
        return "0"
    lo,hi=np.max(x-e*s),np.min(x+e*s)
    for p in range(1,7):
        b=10**(p-1)
        width=(2*b).bit_length()
        a=max(-b,math.ceil((lo-1)*10**p))
        z=min(b,math.floor((hi-1)*10**p))
        if a<=z:
            m=min(z,max(a,round(((lo+hi)/2-1)*10**p)))
            return "1"+format(p-1,"03b")+format(m+b,"0%db"%width)


def take(bits):
    if bits[0]=="0":
        return 1.,bits[1:]
    p=1+int(bits[1:4],2)
    b=10**(p-1)
    width=(2*b).bit_length()
    m=int(bits[4:4+width],2)-b
    if p>6 or abs(m)>b:
        raise ValueError("invalid coefficient")
    return 1+m/10**p,bits[4+width:]


def decode(bits,channel):
    mode,bits=bits[:2],bits[2:]
    if mode=="00":
        values=np.ones(len(channel))
    else:
        a,bits=take(bits)
        if mode=="01":
            values=np.full(len(channel),a)
        else:
            b,bits=take(bits)
            if mode=="10":
                # Two specialist descriptions and the known instrument graph.
                values=np.array([{"neutron":a,"clock":b}[c] for c in channel])
            else:
                # One conditional description with the same two constants.
                values=np.where(channel=="neutron",a,b)
    if bits:
        raise ValueError("unexpected suffix")
    return values


def run(folder):
    rows,x,s=responses()
    group=np.array([r["family"] for r in rows])
    assert group.tolist()==["neutron"]+["clock"]*4
    records=[]
    for e in TOL:
        common=optimal(x,s,e)
        a,b=optimal(x[:1],s[:1],e),optimal(x[1:],s[1:],e)
        pair=None if a is None or b is None else a+b
        for mode,code in enumerate(("" if np.max(abs(x-1)/s)<=e else None,common,pair,pair)):
            packet=None if code is None else format(mode,"02b")+code
            entry=dict(e=e,mode=["fixed","common","two","conditional"][mode],packet=packet)
            if packet:
                y=decode(packet,group)
                assert np.max(abs(x-y)/s)<=e
                entry.update(bits=len(packet),neutron=y[0],clock=y[-1],worst=max(abs(x-y)/s))
                if mode==3:
                    np.testing.assert_array_equal(y,decode("10"+code,group))
                    assert entry["bits"]==records[-1]["bits"]
            records.append(entry)
    # Check which family could predict the other by transferring one estimate.
    pred_clock=np.average(x[1:],weights=s[1:]**-2)
    se_clock=1/np.sqrt((s[1:]**-2).sum())
    rng=np.random.default_rng(SEED)
    z=rng.standard_normal((100000,len(s)))
    tests=[]
    for delta in (0.,.02):
        sample=1.+s*z
        sample[:,0]+=delta
        common=lower(sample,s)
        split=lower(sample[:,1:],s[1:])
        tests.append(dict(shift=delta,n=len(sample),
            p_at_least_observed=(1+int((common>=lower(x,s)).sum()))/(1+len(sample)),
            rates=[dict(e=e,common_fail=float((common>e).mean()),
                        only_split=float(((common>e)&(split<=e)).mean())) for e in TOL]))
    # Equivalence of inertial and gravitational mass assumed, ideal mirror.
    h=6.62607015e-34
    mass=1.67492750056e-27
    g=9.80507
    level=-ai_zeros(4)[0]*(mass*g*g*(h/(2*np.pi))**2/2.)**(1/3)/h
    freq=level[2:]-level[0]
    details=[dict(study=row["study"],ratio=a,sigma=b,pull=(a-1.)/b)
             for row,a,b in zip(rows,x,s)]
    out=dict(measured=details,packets=records,seed=SEED,simulations=tests,
        fixed_worst=max(abs(x-1.)/s),common_floor=lower(x,s),separate_floor=lower(x[1:],s[1:]),
        clocks_fit=pred_clock,clock_se=se_clock,neutron_clock_z=(x[0]-pred_clock)/np.hypot(s[0],se_clock),
        predicted_hz=freq.tolist(),observed_hz=[464.8,649.8],published_uncertainty_hz=[1.3,1.8])
    (folder/"lab.json").write_text(json.dumps(out,indent=2,allow_nan=False,default=float)+"\n")


if __name__=="__main__":
    Path("results").mkdir(exist_ok=True)
    run(Path("results"))
