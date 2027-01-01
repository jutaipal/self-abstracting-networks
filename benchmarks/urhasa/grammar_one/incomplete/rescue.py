"""Post-hoc recovery of random controls lacking a measured type of pair."""
import sys,json
from itertools import permutations
import numpy as np
from fit import save
from .plan import build,OUT
from .acquire import acquire,language,digest
from .space import offsets
from .prepare import Replay


def next_pair(x):
    complete=set()
    options=[]
    for i,row in enumerate(x):
        for a,b in permutations(range(3),2):
            ix=offsets(3,(a,b))
            # Baseline of both receivers and the effect of b on a.
            key=tuple(map(int,row[[4*a,4*b,4*a+b+1]]))
            if min(key)<0:
                continue
            missing=[j for j in ix if row[j]<0]
            if not missing:
                complete.add(key)
            else:
                options.append((len(missing),i,missing,key))
    pending=[p for p in options if p[-1] not in complete]
    return min(pending) if pending else None


def run(binary):
    plans=json.loads((OUT/'control_plans.json').read_text())
    masks=json.loads((OUT/'control_input.json').read_text())
    out={}
    for name,plan in plans.items():
        if plan['status']=='ready':
            continue
        replay=Replay()
        x=np.array(masks[name]['visible'])
        while (question:=next_pair(x)) is not None:
            _,i,js,_=question
            for j in js:
                x[i,j]=replay.read(i,j)
        rec,a=build(x,True,binary)
        result=out[name]=dict(plan=rec,pairs=replay.logs)
        if rec['status']!='ready':
            continue
        for arm in ('off','on'):
            probe=Replay()
            history,k=acquire(rec,a,probe.read,arm)
            result[arm]=dict(details=history,measurements=probe.logs,
                 cost=len(replay.logs)+history['count'],sha=digest(language(a,k)))
    goal=digest(json.loads((OUT/'recovered.json').read_text()))
    for arm in ('off','on'):
        ok=[d[arm]['cost'] for d in out.values() if arm in d and d[arm]['sha']==goal]
        print(arm,len(ok),len(out),'cost',np.mean(ok),min(ok),max(ok))
    save(OUT/'rescue.json',out)


if __name__=='__main__':
    run(sys.argv[1])
