"""Exhaustively price shared, reset and per-clinic rules. Post hoc grammar."""
import numpy as np
from itertools import product
from self_code import subjects, MODES, code, table, OUT


def consume(tail,baseline,arm):
    # Treat the entire remaining suffix as a narrower subinterval of the
    # prefix that belongs to this frame. Re-encoding gives its canonical end.
    y=code(baseline,arm,bits=tail)
    canonical,_=code(np.c_[baseline,y],arm,MODES[int(tail[:3],2)])
    assert tail.startswith(canonical)
    return y,tail[len(canonical):]


def decode(packet,info,labels):
    name,= [k for k,v in labels.items() if packet.startswith(v)]
    tail=packet[len(labels[name]):]
    if name=="pool":
        b=np.concatenate([v[0] for v in info])
        a=np.concatenate([v[1] for v in info])
        y,tail=consume(tail,b,a)
    else:
        selector=tail[:3]
        u,tail=consume(tail,*info[0])
        if name=="reset":tail=selector+tail
        v,tail=consume(tail,*info[1])
        y=np.vstack([u,v])
    assert not tail
    return y


def run():
    panels=list(subjects().values())
    info=[(y[:,:1],a) for y,a in panels]
    y,arm=[np.concatenate([v[i] for v in panels]) for i in (0,1)]
    joined={m:code(y,arm,m) for m in MODES}
    x,z=[{m:code(v,a,m) for m in MODES} for v,a in panels]
    out=[]
    for price,labels in [("pooled_short",dict(pool="0",reset="10",split="11")),
                         ("equal",dict(pool="00",reset="01",split="10")),
                         ("reset_short",dict(pool="10",reset="0",split="11"))]:
        for kind in labels:
            for a,b in product(MODES,repeat=2):
                if kind!="split" and a!=b:continue
                if kind=="pool":body,ideal=joined[a]
                else:
                    body=x[a][0]+z[b][0][3*int(kind=="reset"):]
                    ideal=x[a][1]+z[b][1]
                packet=labels[kind]+body
                got=decode(packet,info,labels)
                np.testing.assert_array_equal(got,y[:,1:])
                header=len(labels[kind])+(6 if kind=="split" else 3)
                out.append(dict(pricing=price,layout=kind,clinic1=a,clinic2=b,header=header,
                         ideal_plus_header=ideal+header,bits=len(packet)))
    assert len(out)==240
    table("layouts.tsv",out)
    for rule in ("pooled_short","equal","reset_short"):
        for scope in ("pool","reset","split"):
            candidates=[z for z in out if z["pricing"]==rule and z["layout"]==scope]
            best=min(q["bits"] for q in candidates)
            print(rule,scope,best,[(q["clinic1"],q["clinic2"],round(q["ideal_plus_header"],4)) for q in candidates if q["bits"]==best])


if __name__=="__main__":run()
