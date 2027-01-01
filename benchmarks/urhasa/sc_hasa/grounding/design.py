"""Select a previously untried intervention without action names or measurements."""
import json
import sys
from pathlib import Path
from san.hasa.urhasa.interventions import pulse, compare


def predictions(supports, q, n):
    a,b=supports
    orientation=compare(a,b)
    if orientation is None:
        return None
    # Reference ordering puts the more permissive response first.
    a,b=supports[orientation],supports[1-orientation]
    outcomes={(pulse(a,q & ~fault),pulse(b,q & ~fault))
              for fault in [0]+[1<<i for i in range(n)]}
    return sorted(outcomes),sorted((y,x) for x,y in outcomes)


def design(supports, n, spent):
    if compare(*supports) is None:
        return None
    for q in sorted(set(range(1,1<<n))-set(spent),key=lambda v:(v.bit_count(),v)):
        left,right=predictions(supports,q,n)
        if set(left).isdisjoint(right):
            return dict(mask=q,classes=[left,right])
    return None


def batch(fits):
    out=[]
    for f in fits:
        if f["mirror"]!=0:
            continue
        supports=sorted(v[0] for v in f["versions"] if len(v)==1)
        q=design(supports,6,[r[0] for r in f["trace"]])
        first=next(r[0] for r in f["trace"] if r[1]!=r[2])
        out.append(dict(seed=f["seed"],probe=q,
                        baseline=dict(mask=first,classes=predictions(supports,first,6)),
                        complete_loss=supports[0]^supports[1]))
    return out


if __name__=="__main__":
    output=batch(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(output,separators=(",",":"))+"\n")
