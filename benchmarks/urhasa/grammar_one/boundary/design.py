"""Search only on learned ordinary response functions and possible origins."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import sys
import numpy as np
from fit import save
from sharing.plan import verify
from exceptions.design import actions
from .identify import OUT,earlier,origins,pulse_space,read,boolean_program


def coloring(edges):
    # A binary alarm on the observation alone must assign opposite bits
    # to endpoints of each disagreement. Self-loops/odd cycles rule it out.
    graph={}
    for a,b in edges:
        graph.setdefault(a,set()).add(b)
        graph.setdefault(b,set()).add(a)
    color={}
    for a in sorted(graph):
        if a in color:
            continue
        color[a]=0
        stack=[a]
        while stack:
            v=stack.pop()
            for u in sorted(graph[v]):
                if u not in color:
                    color[u]=1-color[v]
                    stack.append(u)
                if color[u]==color[v]:
                    return None
    return color


def smallest(sets,full):
    # Enough to exhaust up to the first size with any solutions.
    for n in range(len(sets)+1):
        sol=[]
        for choice in combinations(range(len(sets)),n):
            bits=0
            for i in choice:
                bits|=sets[i]
            if bits==full:
                sol.append(choice)
        if sol:
            return sol
    return []


def archive(edges):
    # All 20 single-response history taps. No apparent test example supplied.
    masks=sorted({a^b for a,b in edges})
    sets=[sum(1<<j for j,v in enumerate(masks) if v>>q&1) for q in range(20)]
    sol=smallest(sets,(1<<len(masks))-1)
    taps=list(sol[0])
    def raw(x):
        return sum((x>>q&1)<<j for j,q in enumerate(taps))
    colors=coloring([(raw(a),raw(b)) for a,b in edges])
    assert colors is not None
    # Synthesize a compact reduction. Exhaust every two-input truth table.
    functions=[]
    for f in range(16):
        def fold(x):
            v=x>>taps[0]&1
            for j in taps[1:]:
                v=f>>(2*v+(x>>j&1))&1
            return v
        if all(fold(a)!=fold(b) for a,b in edges):
            functions.append(f)
    program,_=boolean_program([functions[0]>>j&1 for j in range(4)])
    return dict(taps=taps,solutions=sol,colors=colors,functions=functions,
                reducer=program,delta_masks=masks)


def panels(codes,cube,edges):
    # S specifies inputs. R specifies readout ports. Record vector, count
    # and two possible one-bit compressions of the observations.
    info=[]
    patterns={}
    for m in range(16):
        if m.bit_count()<2:
            continue
        values=dict(zip(codes,(cube[:,m]@(1<<np.arange(4))).tolist()))
        patterns[m]=[values[x]^values[y] for x,y in edges]
        for r in range(1,16):
            rows=[(values[x]&r,values[y]&r) for x,y in edges]
            counts=[(a.bit_count(),b.bit_count()) for a,b in rows]
            info.append(dict(pulse=m,read=r,inputs=m.bit_count(),outputs=r.bit_count(),
                             vector=sum(a!=b for a,b in rows),count=sum(a!=b for a,b in counts),
                             bit=coloring(rows),count_bit=coloring(counts)))
    for kind in ('vector','count','bit','count_bit'):
        hits=[r for r in info if (r[kind]==len(edges) if kind in ('vector','count')
                                  else r[kind] is not None)]
        print(kind,Counter((r['inputs'],r['outputs']) for r in hits))
    covers=[sum(1<<j for j,b in enumerate(row) if b) for row in patterns.values()]
    keys=list(patterns)
    exact={}
    for w in (2,3,4):
        ask=[i for i,m in enumerate(keys) if m.bit_count()<=w]
        valid=smallest([covers[i] for i in ask],(1<<len(edges))-1)
        exact[w]=[[keys[ask[i]] for i in z] for z in valid]
    return dict(records=info,fixed_settings=exact)


def fixed_matrix(bits):
    # Different scalar programs can give the same partition across hypotheses.
    masks={}
    for q,col in enumerate((bits!=bits[:1]).T):
        v=sum(1<<i for i,b in enumerate(col) if b)
        if v and v not in masks:
            masks[v]=q
    return list(masks.values())


def scalar_plans(codes,cube,binary):
    prior=dict(zip(codes,earlier('deletions')['weights'],strict=True))
    @lru_cache(None)
    def proof(rows):
        assert len(rows[0])<=20
        return verify(binary,list(range(len(rows[0]))),[
            dict(label=int(i!=0),row=row) for i,row in enumerate(rows)])
    policies={}
    for width in (2,3,4):
        tests=[(m,j) for w in range(2,width+1) for m in range(16)
               if m.bit_count()==w for j in range(4)]
        cost={}
        for y in codes:
            xs=origins(codes,y)
            if len(xs)==1:
                cost[y]=dict(depth=0,fixed=0,off=[],on=[],random=[0.])
                continue
            a=cube[[codes.index(x) for x in xs]]
            observed=np.stack([a[:,m,j] for m,j in tests],axis=1)
            # Each outcome disagrees with or matches the apparent hypothesis.
            b=(observed!=observed[:1]).astype(int)
            cols=fixed_matrix(b)
            rows=tuple(tuple(map(int,row)) for row in b[:,cols])
            cert=proof(rows)
            d=cert[0][0]
            assert d==cert[1][0]
            weights=np.array([prior[x] for x in xs])
            result=actions(b,weights/weights.sum(),cols,np.arange(len(xs))>0,d)
            rng=np.random.default_rng([y,width,88151])
            order=np.argsort(rng.random((128,len(cols))),axis=1)
            first=b[1:,cols][:,order].argmax(2)+1
            avg=np.r_[first.max(0).mean(),first.mean(1)]
            item=dict(depth=d,fixed=cert[1][0],proof=cert,random=avg.tolist(),
                      query_set=[tests[j] for j in cols],rows=rows)
            for arm,z in result.items():
                clean=z['paths'][0]
                assert all(p==clean[:len(p)] for p in z['paths'])
                item[arm]=[tests[j] for j in clean]
                item[arm+'_weighted']=z['weighted']
            cost[y]=item
        policies[width]=cost
        print(width,Counter(rec['depth'] for rec in cost.values()))
    return policies


def run(binary):
    codes=earlier('model')['tables']
    cube=pulse_space(codes)
    edges=[(x,y) for y in codes for x in origins(codes,y)[1:]]
    history=archive(edges)
    print('history',history['taps'],len(history['solutions']),history['functions'])
    save(OUT/'history.json',history)
    save(OUT/'panels.json',panels(codes,cube,edges))
    save(OUT/'scalar.json',scalar_plans(codes,cube,binary))
    np.savez_compressed(OUT/'predictions.npz',codes=np.array(codes),pulses=cube)


if __name__=='__main__':
    run(sys.argv[1])
