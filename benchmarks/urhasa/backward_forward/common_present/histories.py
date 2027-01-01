"""Find necessary events without selecting a central position or a start state."""
from itertools import combinations, permutations
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

ABC='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'


def compulsory(histories):
    if not histories:
        return set()
    return set.intersection(*map(set,histories))


def split_views(H,p):
    views=set()
    for h in H:
        i=h.index(p)
        views.add((h[:i][::-1],h[i+1:]))
    return views


def describe(H,p):
    views=split_views(H,p)
    left,right=({v[j] for v in views} for j in (0,1))
    sizes=[[len({v[:i] for v in side}) for i in range(len(H[0]))] for side in (left,right)]
    assert all(a==sorted(a) for a in sizes)
    return dict(shared=p,histories=H,positions=sorted({h.index(p) for h in H}),
        equal_side_languages=left==right,distinct_prefixes=sizes,
        exact_reversal_closure=all((r,l) in views for l,r in views))


def zeta(required,tags,n):
    # Bitwise union over all subgraphs. Each path marks its missing vertex.
    out=np.zeros(1<<n,dtype=np.uint8)
    np.bitwise_or.at(out,required,tags)
    for j in range(n):
        cells=out.reshape(-1,2,1<<j)
        cells[:,1] |= cells[:,0]
    return out


def audit(n,undirected,out):
    # Every simple path containing n-1 vertices. Both endpoints are free.
    vertices=range(n)
    edges=list(combinations(vertices,2) if undirected else permutations(vertices,2))
    edge_id={e:i for i,e in enumerate(edges)}
    def mask(h):
        terms=[tuple(sorted(e)) if undirected else e for e in zip(h,h[1:])]
        return sum(1<<edge_id[e] for e in terms)
    paths=list(permutations(vertices,n-1))
    A=np.asarray(paths,dtype=np.uint8)
    required=np.asarray([mask(h) for h in paths],dtype=np.int32)
    missing=np.asarray([sum(vertices)-sum(h) for h in paths],dtype=np.int32)
    avoid=zeta(required,1<<missing,len(edges))
    full=(1<<n)-1
    size=1<<len(edges)
    # Independent check via an explicit all-path comparison in each graph.
    by_miss=np.argsort(missing)
    positions=np.zeros(size,dtype=np.uint8)
    forced=np.zeros(size,dtype=np.uint8)
    classes=Counter()
    examples={}
    for lo in range(0,size,256):
        ids=np.arange(lo,lo+256)
        matches=(ids[:,None]&required)==required
        active=matches.any(axis=1)
        positions[ids[~active]]=32  # unused sixth bit marks empty support
        omitted=matches[:,by_miss].reshape(len(ids),n,len(paths)//n).any(axis=2)
        assert np.array_equal(omitted.dot(1<<np.arange(n)),avoid[ids])
        core=(~omitted)&active[:,None]
        forced[ids]=core.dot(1<<np.arange(n))
        counts=core.sum(axis=1)
        classes['empty_family']+=int((~active).sum())
        classes['no_common']+=int((active&(counts==0)).sum())
        classes['several_common']+=int((counts>1).sum())
        for i in np.flatnonzero(counts==1):
            g=int(ids[i])
            x=int(core[i].argmax())
            H=[paths[k] for k in np.flatnonzero(matches[i])]
            assert compulsory(H)=={x}
            hit=describe(H,x)
            positions[g]=sum(1<<j for j in hit['positions'])
            middle=(n-1)//2
            label='always_middle' if hit['positions']==[middle] else (
                'mixed' if middle in hit['positions'] else 'never_middle')
            if undirected:
                assert hit['equal_side_languages'] and hit['exact_reversal_closure']
            classes[label]+=1
            classes['unique']+=1
            classes['equal_side_languages']+=int(hit['equal_side_languages'])
            classes['closed']+=int(hit['exact_reversal_closure'])
            if label not in examples and len(H)<=32:
                # Relabel all events. No positional code or special event ID.
                for pi in (tuple(reversed(range(n))),tuple((u+1)%n for u in vertices)):
                    renamed=[tuple(pi[u] for u in h) for h in H]
                    assert compulsory(renamed)=={pi[x]}
                examples[label]=dict(graph=g,edges=[e for j,e in enumerate(edges) if g&(1<<j)],**hit)
    assert sum(classes[k] for k in ('empty_family','no_common','several_common','unique'))==size
    assert classes['unique']==sum(classes[k] for k in ('always_middle','mixed','never_middle'))
    label='undirected' if undirected else 'directed'
    raw=''.join(ABC[int(a)]+ABC[int(b)] for a,b in zip(forced,positions))
    (out/(label+'.txt')).write_text(raw+'\n')
    return dict(graphs=size,n=n,edges=edges,counts={k:classes[k] for k in
        ('empty_family','no_common','several_common','unique','always_middle','mixed',
         'never_middle','equal_side_languages','closed')}, examples=examples)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    report={}
    for n,undirected in [(6,True),(4,False)]:
        item=audit(n,undirected,out)
        label='undirected' if undirected else 'directed'
        report[label]=item
        print(label,item['counts'])
    # Unordered observations. Each of five readings has two possible hidden
    # states. Search all simple five-vertex paths in the supplied graph.
    base=[(0,9),(1,9),(2,1),(3,2),(4,9),(5,9),(6,5),(7,6)]
    extra=[(0,8),(1,8)]
    def sensor(x):
        return x%4 if x<8 else 4
    readings=sorted([2,0,4,3,1])
    def routes(edges):
        links=set(edges)|{(b,a) for a,b in edges}
        return [h for h in permutations(range(10),5)
                if sorted(map(sensor,h))==readings and all(e in links for e in zip(h,h[1:]))]
    core_routes=routes(base)
    all_routes=routes(base+extra)
    shared=compulsory(core_routes)
    assert len(shared)==1
    point,=shared
    main_case=describe(core_routes,point)
    assert main_case['exact_reversal_closure'] and main_case['positions']==[1,3]
    assert not compulsory(all_routes)
    main_case.update(edges=base,extra=extra,observations=readings,
                     full_to_observed=list(map(sensor,range(10))),
                     shared_after_extra=sorted(compulsory(all_routes)))
    report['unordered']=main_case
    # Joint sensing. The second detector counts states in a fixed class
    # {1,3,5,7,9}. The class travels with the labels under a relabelling.
    universe=list(permutations(range(10),5))
    def count(h):
        return sum(x%2 for x in h)
    def panel(H):
        shared=compulsory(H)
        lookup=set(H)
        assert all(h[::-1] in lookup for h in H)
        return dict(size=len(H),shared=sorted(shared),
                    positions=sorted({h.index(x) for h in H for x in shared}))
    first=[h for h in universe if sorted(map(sensor,h))==readings]
    second=[h for h in universe if count(h)==3]
    joint=[h for h in first if count(h)==3]
    wrong=[h for h in first if count(h)==2]
    combined=[h for h in all_routes if count(h)==3]
    assert not compulsory(first) and not compulsory(second)
    assert compulsory(joint)=={9} and compulsory(wrong)=={8}
    assert combined==core_routes
    report['second_detector']={k:panel(hs) for k,hs in (
        ('sensor_only',first),('count_only',second),('both',joint),
        ('both_count_shifted',wrong),('sensor_graph',all_routes),('both_graph',combined))}
    print('second detector', report['second_detector'])
    # Explicit conditional prefix code. This is a cost sensitivity experiment.
    # All paths within the base graph cost four. Paths requiring an added
    # edge cost five. We also check a code without the surcharge.
    paths=[(0,9,1,2,3),(4,9,5,6,7)]
    pairs=paths+[h[::-1] for h in paths]
    H=pairs+[(0,9,5,6,7),(4,9,1,2,3)]
    H+= [h[::-1] for h in H[4:]]
    H += [(0,8,1,2,3),(3,2,1,8,0)]
    assert set(H[:8])==set(core_routes) and set(H)==set(all_routes)
    codes=[format(i,'04b') for i in range(8)]+['10000','10001']
    assert all(not a.startswith(b) for a,b in permutations(codes,2))
    report['noncentral']=describe(pairs,9)
    assert compulsory(pairs)=={9} and report['noncentral']['positions']==[1,3]
    assert report['noncentral']['equal_side_languages']
    report['budget']=[]
    for bits in range(3,6):
        subset=[h for c,h in zip(codes,H) if len(c)<=bits]
        necessary=compulsory(subset)
        avoid=[min([bits+1]+[len(c) for c,h in zip(codes,H) if x not in h]) for x in range(10)]
        assert not subset or necessary=={x for x,v in enumerate(avoid) if v>bits}
        report['budget'].append(dict(bits=bits,admitted=len(subset),common=sorted(necessary),
                                     bypass_capped=avoid))
    report['catalogue']=dict(zip(codes,H))
    same_width={format(i,'04b'):h for i,h in enumerate(H)}
    assert not compulsory(list(same_width.values()))
    report['flat_code']=same_width
    report['oriented_control']=describe(paths,9)
    assert not report['oriented_control']['equal_side_languages']
    (out/'histories.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
