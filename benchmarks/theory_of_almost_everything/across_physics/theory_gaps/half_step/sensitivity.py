"""Post-hoc tie audit and finite-scale checks on the supplied calculator."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import csv
import json
from pathlib import Path
import os
import numpy as np
from streams import candidates, material, STRIDES, OUT, RULES


def all_bits(name):
    with (Path(os.environ["RADIATION"])/(name+".csv")).open() as f:
        rows=csv.reader(f)
        next(rows)
        times=[Decimal(row[1].strip()) for row in rows]
    diffs=[(b-a)-(c-b) for a,b,c in zip(times[::3],times[1::3],times[2::3])]
    return np.array([int(d>0) for d in diffs if d],dtype=np.uint8)


def ties(tapes,bank,name):
    bits=all_bits(name)
    params,packed=bank
    err=np.bitwise_count(packed^np.packbits(bits[:256])).sum(1,dtype=np.int32)
    d=np.minimum(err,256-err)
    n=min(len(bits),832)
    results=[]
    for i in np.flatnonzero(d==d.min()):
        rule,k,j=params[i]
        flip=int(err[i]>128)
        forecast=tapes[rule][k+STRIDES[j]*np.arange(n)]^flip
        matches=forecast==bits[:n]
        results.append(dict(name=RULES[rule],offset=k,stride=STRIDES[j],invert=flip,
            first256=int(matches[288:544].sum()),second256=int(matches[544:800].sum()),
            both=int(matches[288:800].sum()),extra32=int(matches[800:832].sum())))
    return results


def scales():
    original=json.loads((OUT/"gemini.json").read_text())
    update=json.loads((OUT/"gemini2.json").read_text())
    assert all(original[k]==update[k] for k in original)
    a=original["1_bmv_gravity_seam"]
    d=200
    mixed=[]
    for separation in (20,100,200,1000):
        # Left alternatives 0,L, right alternatives D+L,D+2L.
        distances=[d+separation,d+2*separation,d,d+separation]
        coeff=abs(d*sum(F(s,r) for s,r in zip((1,-1,-1,1),distances)))
        mixed.append(dict(distance_um=distances,ratio=str(coeff),
                 phase=float(coeff)*a["gravitational_entanglement_phase_rad"]))
    # One half-life of observation with a distinct no-event symbol.
    # Sum of a truncated geometric series times conditional binary entropy.
    with localcontext() as ctx:
        ctx.prec=90
        n=Decimal(5730)*Decimal("365.25")*86400*10**9
        log2=Decimal(2).ln()
        decay=(-log2/n).exp()
        prob=1-decay
        binary=-(prob*prob.ln()+decay*decay.ln())/log2
        geom=binary/prob
        finite=(1-decay**int(n))*geom
        assert abs(geom/2-finite)<Decimal("1e-50")
        assert abs(float(geom)-original["3_radioactive_information_wind"]["timestamp_bits_per_decay"])<1e-12
    # Exact integer scale for the three Gaussian inputs in the calculator.
    def sq(x,y):
        return x*x+y*y
    z=[(10,5),(-7,12),(3,-9)]
    third=0
    for mask in range(8):
        a0,b0=[sum(z[j][i] for j in range(3) if mask&(1<<j)) for i in range(2)]
        third+=(-1)**(3-mask.bit_count())*sq(a0,b0)
    assert third==0
    return dict(geometry=mixed,one_half_life_bins=str(n),geometric_bits=float(geom),
                censored_bits=float(finite),exact_third=third,half_not_K3=0+0-(-1))


if __name__=="__main__":
    assert __debug__
    t=material()
    b=candidates(t)
    data={s:ties(t,b,s) for s in ("Pechblende","Radon")}
    data["sensitivity"]=scales()
    (OUT/"sensitivity.json").write_text(json.dumps(data,indent=1)+"\n")
    print(data)
