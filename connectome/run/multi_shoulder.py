"""Additional diagnostic for gated two-node extensions. Never alters strict calls."""
import argparse,ast,csv,json
from collections import defaultdict
from pathlib import Path
from excess_score import saved_score
from replay_autoseed import records,screen,decode

def directions(parent,scores):
    if len(parent) not in (0,2):raise ValueError('expected four or six node parent')
    roles=(0,)*4+(1,)*len(parent)+(2,2)
    graphs={p:decode(parent+p) for p,z in scores.items() if z>0 and len(p)==2}
    links={};buckets=defaultdict(set)
    for p,_,keys in records(graphs,roles):
        links[p]=set(keys)
        for k in links[p]:buckets[k].add(p)
    return links,buckets,roles[:-1]

def diagnose(parent,scores,gate):
    peaks,shoulders,ties=screen(parent,scores)
    links,buckets,tag=directions(parent,scores)
    out=[]
    for p in sorted(set(gate)&links.keys()-peaks-shoulders.keys()-ties):
        blockers={q for k in links[p] for q in buckets[k] if q!=p and scores[q]>=scores[p]}
        if len(blockers)<2 or any(scores[q]==scores[p] for q in blockers):continue
        facets=[k for k in links[p] if k[0]==tag]
        shared=[k[1] for k in facets if blockers<=buckets[k]]
        clear=[k[1] for k in facets if blockers.isdisjoint(buckets[k])]
        if shared and clear and blockers&peaks:
            out.append(dict(path=p,blockers=sorted(blockers),shared=sorted(shared),
                            clear=sorted(clear),excess_numerator=scores[p]))
    return out

def replay(snapshot,cache):
    par=snapshot['parameters']
    if par['motif']!=4095:raise ValueError('requires 4095')
    screens={}
    for r in snapshot['rows']:
        p=tuple(r['parent'])
        if len(p)>2:continue
        if screens.setdefault(p,r['cache'])!=r['cache']:raise ValueError('ambiguous cache')
    if not screens:raise ValueError('no screens')
    for parent,folder in screens.items():
        if len(folder)!=24 or any(c not in '0123456789abcdef' for c in folder):raise ValueError('cache key')
        with (cache/folder/'scores.tsv').open() as f:
            rows={ast.literal_eval(r['path']):r for r in csv.DictReader(f,delimiter='\t')}
        scores={p:saved_score(r,par['draws']) for p,r in rows.items()}
        gate={p for p,r in rows.items() if scores[p]>0 and float(r['adjusted_p_positive'])<=par['alpha']/par['max_tests']}
        peaks,sh,_=screen(parent,scores)
        extra=diagnose(parent,scores,gate)
        for e in extra:
            r=rows[e['path']]
            e.update(observed=int(r['count']),expected=float(r['expected']),p=float(r['adjusted_p_positive']))
        yield dict(parent=parent,cache=folder,draws=par['draws'],types=len(rows),gate=len(gate),
                   peaks=sorted(gate&peaks),shoulders=sorted(gate&sh.keys()),extra=extra)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('snapshot',type=Path);ap.add_argument('cache',type=Path)
    args=ap.parse_args()
    for r in replay(json.loads(args.snapshot.read_text()),args.cache):print(json.dumps(r),flush=True)
