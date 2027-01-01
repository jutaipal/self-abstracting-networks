"""Optional normal-ordering example. Fix lightest mass to zero by hypothesis."""
from physics import Quantity, inputs, F, syntax, pack, unpack, OUT, table
from math import sqrt

# PDG 2026 lepton table, pp. 10-11. Phase in units of pi, narrower side.
VALUES=[Quantity("SM",name,F(value),F(width),unit,"oscillation")
        for name,value,width,unit in [
            ("sin2th12","0.307","0.012","1"),
            ("sin2th13","0.0217","0.0007","1"),
            ("sin2th23","0.533","0.018","1"),
            ("CPphase","1.21","0.17","pi rad"),
            ("dm21_sq","7.60e-5","0.17e-5","eV^2"),
            ("dm32_sq","2.445e-3","0.023e-3","eV^2")]]


def run():
    qs=inputs()
    vals=[]
    costs=[]
    for mode,raw in syntax().items():
        if mode=="GR":continue
        raw=raw.replace(b"eR(1,1,-6)",b"eR(1,1,-6),nuR(1,1,0)").replace(
            b"+h.c.",b"+bar(LL)*PMNS(l12,l13,l23,dl)*diag(0,y2,y3)*tilde(H)*nuR+h.c.")
        assert raw.count(b"PMNS")==1 and raw.count(b"nuR")==2
        q=qs[:19]+VALUES+([] if mode=="SM" else qs[19:])
        trials=[]
        for base in (2,10):
            for z in (False,True):
                law,params=pack(mode,raw,q,base,z)
                mode2,raw2,read=unpack(law+params)
                assert (mode2,raw2)==(mode,raw)
                assert all(abs(v-r.value)<=r.width for v,r in zip(read,q,strict=True))
                trials.append((len(law+params),len(law),base,read,law+params))
        cost,l,base,read,bits=min(trials)
        assert len(bits)==cost
        (OUT/(mode+"_nu.bits")).write_text(bits+"\n")
        costs.append(dict(mode=mode,radix=base,structure=l,params=cost-l,total=cost))
        if mode=="SM":
            for r,v in zip(VALUES,read[19:],strict=True):
                vals.append(dict(name=r.name,value=float(r.value),width=float(r.width),units=r.units,
                                 decoded=float(v)))
    table("neutrinos.tsv",vals)
    table("extended.tsv",costs)
    print(costs)
    m2=sqrt(float(VALUES[-2].value))
    m3=sqrt(float(VALUES[-2].value+VALUES[-1].value))
    print("Mass sum (eV)",m2+m3)


if __name__=="__main__":run()
