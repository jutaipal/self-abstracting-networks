"""Exact visibility test. A removed positive edge changes a positive walk sum
iff at least one sensory-to-output path of the requested length uses that edge.
We allow repeated vertices, hence 'path' here means a walk.
"""
from collections import deque, Counter
from pathlib import Path
import csv,json,sys
from maps import annotations,RESULTS,decode,get_terms
import numpy as np

def dist(w,origins):
    d=np.full(len(w),np.inf)
    d[origins]=0
    q=deque(origins)
    while q:
        i=q.popleft()
        js=np.flatnonzero((w[i]>0)&np.isinf(d))
        d[js]=d[i]+1
        q.extend(js)
    return d

def verify(folder,stats):
    model=decode((RESULTS/'fly_selected.cgm').read_bytes())
    w=model.adjacency()
    a=annotations(folder,model.ids,'fly')
    c=np.array([b[0] for b in a])
    s=dist(w,np.flatnonzero(c=='sensory'))
    e=dist(w.T,np.flatnonzero(np.isin(c,['DN-VNC','DN-SEZ'])))
    summary=Counter()
    with open(stats/'sensitivity.csv') as data, open(stats/'distance.csv','w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['term','steps_to_source','steps_from_target','first_affected_step'])
        for i,((u,v),row) in enumerate(zip(get_terms(model),csv.DictReader(data),strict=True)):
            assert int(row['term'])==i
            a=min(s[j] for j,g in u)
            b=min(e[j] for j,g in v)
            k=a+1+b
            for name in ['receiver','sender']:
                assert (k<=8)==(float(row[name+'_remove'])>0)
            fmt=lambda j: int(j) if np.isfinite(j) else 'unreachable'
            wr.writerow([i,fmt(a),fmt(b),fmt(k)])
            summary[str(fmt(k))]+=1
    print(summary)
    (stats/'distance.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
