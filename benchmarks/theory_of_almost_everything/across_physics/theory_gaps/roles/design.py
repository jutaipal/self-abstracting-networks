"""Finite designs before any spectrum is loaded. The basis has only
scalar readings and + / - operations. No expected paths are specified."""
from itertools import combinations, product
from pathlib import Path
import json

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

EDGES = tuple(str(i)+str(j) for i,j in combinations(range(4),2))
ZERO = (0,0,0,0)
SITES = [(0,b,c,0) for b,c in product((-12,0,12),repeat=2) if b or c]
ONE = [x for x in SITES if x.count(0)==3]
SHIFT = [(v,)*4 for v in (-12,12)]
OLD = ("02","03","12","13")
TASKS = {
    "unrestricted": (EDGES, [ZERO]+SITES, False),
    "separate_roles": (("02","03","12","13"), SITES, False),
    "triangle": (("01","02","12"), [(0,x,0,0) for x in (-12,12)],False),
    "touch": (("01","02","12"), [(0,x,0,0) for x in (-6,6)],False),
    "extend_rectangle": (EDGES,SHIFT,False,OLD),
    "extend_both_sites": (EDGES,SITES,False,OLD),
    "uniform": (EDGES, SHIFT, False),
    "uniform_offset": (EDGES, SHIFT, True),
    "missing_shortcuts": (("01","12","23","03"),SHIFT,False),
    "unknown_site": (EDGES, ONE, False),
    "unknown_site_offset": (EDGES, ONE, True),
    "mixed_sites": (EDGES, SITES, False),
    "mixed_sites_offset": (EDGES, SITES, True)
}


def probes(menu, worlds, uncalibrated, radius=1):
    def add(edge,sign):
        i,j = map(int,edge)
        def step(state):
            last,balance,coeff,n = state
            if edge<=last:
                return None
            new = balance.copy()
            new[i] -= sign
            new[j] += sign
            g = coeff.copy()
            g[j] += sign
            return edge,new,g,n+1
        return step

    def read(state):
        _,balance,g,n = state
        # Exact interval over unbounded unknown state values and bias.
        # If any such coefficient survives, the reading is uninformative
        # in isolation. The subset audit handles joint nuisance sharing.
        if not n or any(balance) or (uncalibrated and sum(g)):
            return None
        scores = np.asarray(worlds,dtype=np.int64) @ g
        return scores-n*radius,scores+n*radius
    actions = {token+e:add(e,s) for e in sorted(menu) for s,token in [(1,"+"),(-1,"-")]}
    return Engine.probes(("",[0]*4,[0]*4,0),actions,{"signed":read},depth=len(menu))


def ambiguity(menu,d,bias,radius=1):
    # Independent of the writer. Search integer shortest paths by
    # Bellman-Ford with a zero-cost super-source, then verify the actual
    # two state tables and overlapping reading on every queried edge.
    arcs = []
    for e in menu:
        a,b = map(int,e)
        v = d[b]+bias
        arcs.extend([(a,b,v+2*radius),(b,a,-v+2*radius)])
    h = [0]*4
    for _ in range(4):
        old = h[:]
        for a,b,v in arcs:
            h[b] = min(h[b],h[a]+v)
        if h==old:
            shared = []
            for e in menu:
                a,b = map(int,e)
                first,second = h[b]-h[a],d[b]+bias
                value = max(first,second)-radius
                assert max(abs(first-value),abs(second-value))<=radius
                shared.append(value)
            return dict(shift=bias,role=d,potential=h,record=shared)
    return None


def search(menu, alternatives, bias, prior=()):
    worlds = [ZERO,*alternatives]
    labels = ["shared"]+["different"]*len(alternatives)
    per_size = []
    failures = {}
    best = None
    extra = sorted(set(menu)-set(prior))
    for cost in range(len(extra)+1):
        count = 0
        for new in combinations(extra,cost):
            sub = tuple(sorted(prior+new))
            obs = probes(sub,worlds,bias)
            plan = Engine.design(labels,obs,radius=0)
            # A finite list of bias witnesses suffices on failure. On
            # success every returned expression cancels any integer bias.
            clash = next((w for d in alternatives for b in ((0,12,-12,6,-6) if bias else (0,))
                          if (w:=ambiguity(sub,d,b)) is not None),None)
            assert bool(plan.indices) == (clash is None), (sub,alternatives,bias)
            if clash is not None:
                failures[",".join(sub)] = clash
                continue
            selected = [obs[i] for i in plan.indices]
            count += 1
            key = (len(selected),-plan.gap,sub)
            if best is None or key<best[0]:
                best = (key,dict(cost=cost,edges=sub,new_edges=new,margin=plan.gap,
                        words=[p.word for p in selected],intervals=[
                        [p.low.astype(int).tolist(),p.high.astype(int).tolist()] for p in selected]))
        per_size.append(count)
        if best is not None:
            break
    return dict(worlds=worlds,unknown_offset=bias,menu=menu,prior=prior,radius=1,
                minimum=best[1] if best else None,successful_by_size=per_size,
                lower_bound_examples=len(failures)),failures


def main():
    results = {}
    Path("certificates").mkdir(exist_ok=True)
    for name,args in TASKS.items():
        item,failures = search(*args)
        results[name] = item
        (Path("certificates")/(name+".json")).write_text(json.dumps(failures,separators=(",",":"))+"\n")
        print(name, item["minimum"] and (item["minimum"]["cost"],item["minimum"]["words"]))
    Path("design.json").write_text(json.dumps(results,indent=1)+"\n")


if __name__ == "__main__":
    main()
