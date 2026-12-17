"""R006: seed aggregate as a new statistical feature, test previously hidden members."""
from benchmark import associations,synth,map_scores,embed,metrics
from pathlib import Path
import numpy as np
import json,csv
from scipy.stats import hypergeom
OUT=Path(__file__).resolve().parent

def holm(p,alpha=.05):
    p=np.asarray(p); accept=np.zeros(len(p),bool)
    for i,j in enumerate(np.argsort(p)):
        if p[j]>alpha/(len(p)-i): break
        accept[j]=True
    return accept

def cores(a):
    i,j,p,r=associations(a); adj=[set() for _ in range(a.shape[1])]
    for u,v in zip(i[(p<.001)&(r>.08)],j[(p<.001)&(r>.08)]): adj[int(u)].add(int(v)); adj[int(v)].add(int(u))
    left=set(range(a.shape[1])); groups=[]
    while left:
        u=max(sorted(left),key=lambda z:len(adj[z]&left)); g=[u]; cand=adj[u]&left
        while cand:
            v=max(sorted(cand),key=lambda z:len(adj[z]&cand)); g.append(v); cand &= adj[v]
        left.difference_update(g)
        if len(g)>=2: groups.append(sorted(g))
    return groups

def member_p(x,g,j,mode):
    # Exclude j from seed to avoid testing a variable against itself.
    others=[k for k in g if k!=j]
    if not others: return 1.
    h=(x[:,others].sum(1)>=np.ceil(.75*len(others))) if mode=="aggregate" else x[:,others[0]].astype(bool)
    z=x[:,j].astype(bool); return float(hypergeom.sf((h&z).sum()-1,len(x),h.sum(),z.sum()))

def expand(a,b,mode="aggregate"):
    groups=cores(a); tests=[]
    for k,g in enumerate(groups):
        for j in range(a.shape[1]):
            p=member_p(a,g,j,mode)
            if p<.001: tests.append((k,j,p,member_p(b,g,j,mode)))
    accept=holm([t[3] for t in tests]); new=[[] for g in groups]
    for t,ok in zip(tests,accept):
        if ok: new[t[0]].append(t[1])
    # Keep a group only if >=2 of its original seed coordinates are confirmed.
    new=[g for g,core in zip(new,groups) if len(set(core)&set(g))>=2]
    return groups,new,tests,accept.tolist()

def main():
    rows=[]; detail=[]; all_coords=[]
    for case,seed in [('synthetic',6200),('synthetic',6201),('synthetic',6202),('synthetic',6203),('null',6200),('null',6201)]:
        a,b,x,y,truth=synth(seed,case=='null'); old,new,tests,acc=expand(a,b); _,single,stests,sacc=expand(a,b,"single")
        from benchmark import discover
        baseline,edges,_=discover(a,b)
        def measure(groups):
            return [max([len(set(g)&set(t)) for g in groups],default=0) for t in truth]
        for method,groups in [('pair_cliques',baseline),('aggregate_expansion',new),('single_expansion',single)]:
            selected=set(sum(groups,[])); true=set(sum(truth,[])) if case=='synthetic' else set()
            row=dict(case=case,seed=seed,method=method,groups=len(groups),true_coordinates=len(selected&true),false_coordinates=len(selected-true),best_overlap_by_prevalence=json.dumps(measure(groups)),macro_ap='',rare_ap='')
            if case=='synthetic' and len(groups)>=2:
                ap,macro,_=metrics(map_scores(x,groups),y);row.update(macro_ap=macro,rare_ap=ap[-1])
            rows.append(row)
        detail.append(dict(case=case,seed=seed,discovery_cores=old,baseline=baseline,expanded=new,tests=tests,accepted=acc,single=single,single_tests=stests,single_accepted=sacc,truth=truth))
        with open(OUT/'expansion_metrics.tsv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
        (OUT/'expansion_catalogues.json').write_text(json.dumps(detail,indent=2))
        print(case,seed,rows[-3:],flush=True)
if __name__=='__main__':main()
