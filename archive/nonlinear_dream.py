"""Local Boolean circuit refactoring using internally generated activity.
No external examples are used for selection. Python + NumPy only.
"""
import numpy as np
from itertools import combinations

def run(seed=0):
    rng=np.random.default_rng(seed)
    n=12
    # Existing circuit: four outputs, each enumerates eight particular cases.
    # Each case is an AND of three inputs; output is OR of cases.
    graph={i:('INPUT',()) for i in range(n)}
    outputs=[]
    for k in range(4):
        groups=[(0,1),(2,3),(4+2*k,5+2*k)]
        terms=[]
        from itertools import product
        for term in product(*groups):
            j=len(graph); graph[j]=('AND',term); terms.append(j)
        j=len(graph); graph[j]=('OR',tuple(terms)); outputs.append(j)
    def evaluate(g,x,all_nodes=False):
        v={i:x[:,i] for i in range(n)}
        def get(i):
            if i not in v:
                op,parents=g[i]; a=np.stack([get(p) for p in parents]); v[i]=a.all(0) if op=='AND' else a.any(0)
            return v[i]
        y=np.stack([get(i) for i in outputs],1)
        return (y,v) if all_nodes else y
    def clean(g):
        used=set(range(n))
        def visit(i):
            if i in used:return
            used.add(i)
            for p in g[i][1]:visit(p)
        for i in outputs:visit(i)
        return {i:g[i] for i in used}
    def cost(g):return sum(4+8*len(p) for i,(op,p) in g.items() if i>=n)
    def stats(g):return len(g)-n,sum(len(p) for op,p in g.values()),cost(g)
    dream=rng.integers(0,2,(8192,n),dtype=np.int8).astype(bool)
    ref=evaluate(graph,dream); original=graph.copy()
    print('initial gates, edges, cost:',stats(graph))
    # Local proposals: distributivity on two children, common-input factoring,
    # duplicate merge, and associative flattening. No target depth or width.
    def proposals(g):
        new=max(g)+1
        for i,(op,ps) in g.items():
            if i<n:continue
            for a,b in combinations(ps,2):
                oa,pa=g[a]; ob,pb=g[b]
                if oa==ob and oa!=op and oa!='INPUT':
                    common=set(pa)&set(pb)
                    if common and len(set(pa)-common)==1 and len(set(pb)-common)==1:
                        h=g.copy(); h[new]=(op,tuple(sorted((set(pa)|set(pb))-common))); h[new+1]=(oa,tuple(sorted(common))+(new,)); h[i]=(op,tuple(p for p in ps if p not in (a,b))+(new+1,)); yield clean(h),'factor'
            for a in ps:
                if g[a][0]==op:
                    h=g.copy();h[i]=(op,tuple(sorted(set(ps)-{a}|set(g[a][1]))));yield clean(h),'flatten'
            if len(ps)==1 and i not in outputs:
                h={j:(o,tuple(ps[0] if p==i else p for p in pp)) for j,(o,pp) in g.items()};yield clean(h),'bypass'
        seen={}
        for i,(op,ps) in g.items():
            if i<n:continue
            key=op,tuple(sorted(ps))
            if key in seen and i not in outputs:
                a=seen[key];h={j:(o,tuple(a if p==i else p for p in pp)) for j,(o,pp) in g.items()};yield clean(h),'merge'
            else:seen[key]=i
    # Greedy MDL search with a short lookahead through temporary cost increases.
    for step in range(200):
        cand=[]
        for h,kind in proposals(graph):
            if np.array_equal(evaluate(h,dream),ref):cand.append((cost(h),rng.random(),h,kind))
        if not cand:break
        c,_,h,kind=min(cand,key=lambda x:x[:2])
        if c>=cost(graph):
            # Search one more local step to permit recruitment before pruning.
            best=None
            for _,_,mid,k in sorted(cand,key=lambda x:x[:2])[:20]:
                for hh,kk in proposals(mid):
                    cc=cost(hh)
                    if cc<cost(graph) and (best is None or cc<best[0]) and np.array_equal(evaluate(hh,dream),ref):best=(cc,hh,k+'+'+kk)
            if best is None:break
            c,h,kind=best
        graph=h
        print(step+1,kind,stats(graph))
    # Exhaustive evaluation only AFTER selection.
    test=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
    print('final:',stats(graph),'exhaustive mismatches:',np.count_nonzero(evaluate(graph,test)!=evaluate(original,test)))
    for i in sorted(graph):
        if i>=n:print(i,graph[i], 'OUTPUT' if i in outputs else '')
if __name__=='__main__':run()
