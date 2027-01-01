"""Blind structure and semantic audit. No fitting or adaptive selection."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from induce import convert, load_writer
from native import (SEEDS, sc, raw, ha, density_conflict, conflict, frame_supports_route, route)
from san.hasa.urhasa import Untranslated

# Independent ideal laws. These are held out from the training module.
def weights(name):
    if name in ("inject", "peel"):
        return (F(1), F(0))
    if name.startswith("fuse"):
        n=int(name[-1])
        return (F(1,n),)*n
    a={"quarter":F(1,4),"half":F(1,2),"third":F(1,3),"three_eighths":F(3,8)}[name]
    return (1-a,a)


def linear_form(tree,names):
    # Exact leaf mass, including zero-mass operands and repeated variables.
    @lru_cache(None)
    def visit(t):
        if isinstance(t,int):
            return {t:F(1)}
        ans=Counter()
        for c,sub in zip(weights(names[t[0]]),t[1:],strict=True):
            if c:
                for k,v in visit(sub).items():
                    ans[k] += c*v
        return dict(ans)
    return visit(tree)


def maxerr(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def native(tree, side, xs, config, *, log=None, use_calibration=False):
    names = config["measurements"]["names"][side]
    def visit(t, pos):
        if type(t) is int:
            return xs[t]
        labels=[pos+str(k) for k in range(len(t)-1)]
        children=[visit(c,lab) for c,lab in zip(t[1:],labels)]
        name=names[t[0]]
        if side=="B":
            return ha(name,children)
        bp=sc(name,children,labels)
        if log is not None and bp.base_concept is not None:
            # Independent witness: only emitted rule and invariant, no mode metadata.
            rule,=bp.nested_injection_rules
            if rule.startswith("Orthogonally nest "):
                present=True
            elif rule.startswith("PEEL / SUBTRACT "):
                present=False
            else:
                raise AssertionError(rule)
            if ("["+labels[1]+"]" not in rule or "'probe-"+labels[1]+"'" not in rule
                  or "keep-"+labels[0] not in bp.locked_crystal_invariants[0]):
                raise AssertionError((rule,bp.locked_crystal_invariants))
            log[pos]=(present,children[0],children[1])
        if use_calibration:
            return convert(raw(bp,config["measurements"]["permutation"]), config["alignment"])
        return (np.array(bp.target_vector_7d[-3:])+1)/2
    return visit(tree,"r")


def translate_effects(tree, signs, writer):
    # Augmented interface. Retain address and the two translated arguments.
    # The bare numerical writer cannot emit these obligations.
    def visit(t,path):
        if type(t) is int:
            return
        if t[0] in signs:
            yield (path,route(path,{path+"1":signs[t[0]]}),writer.write(t[1]),writer.write(t[2]))
        for i,sub in enumerate(t[1:]):
            yield from visit(sub,path+str(i))
    return list(visit(tree,"r"))


def test_effects(t,xs,config,writer,log):
    result=[]
    compiled=translate_effects(t,config["signs"]["learned"],writer)
    if set(log)!={c[0] for c in compiled}:
        raise AssertionError("dropped or invented action")
    for path,condition,a,b in compiled:
        expected,u,v=log[path]
        answers=[frame_supports_route({path+"1":world},condition) for world in (False,True)]
        ok=(answers==[not expected,expected])
        inv=maxerr(u,native(a,"B",xs,config))
        arg=maxerr(v,native(b,"B",xs,config))
        result.append([path,int(expected),int(ok),inv,arg])
    return result


def sample_tree(rng,names,depth):
    values=[]
    def rec(d):
        if d<=0:
            i=len(values)
            values.append(rng.integers(1,10000,3).tolist())
            return i
        sym=str(rng.choice(list(names)))
        arity=3 if names[sym]=="fuse3" else 2
        spine=int(rng.integers(arity))
        return (sym,*(rec(d-1 if i==spine else int(rng.integers(min(3,d))))
                      for i in range(arity)))
    t=rec(depth)
    return t,values


def test_one(t,inputs,side,fit,writers):
    names=fit["measurements"]["names"]
    other={"A":"B","B":"A"}[side]
    fw,bw=writers[side],writers[other]
    target=fw.write(t)
    back=bw.write(target)
    expect=linear_form(t,names[side])
    exact=linear_form(target,names[other])==expect
    exact_back=linear_form(back,names[side])==expect
    truth=[float(sum(c*F(inputs[k][j],10000) for k,c in expect.items())) for j in range(3)]
    xs=np.array(inputs)/10000.
    log={}
    orig=native(t,side,xs,fit,log=log)
    y=native(target,other,xs,fit,use_calibration=True)
    err=maxerr(orig,y)
    rt=maxerr(native(back,side,xs,fit,use_calibration=True),orig)
    action=test_effects(t,xs,fit,fw,log) if side=="A" else []
    try:
        writers["one"+side].write(t)
        simple=True
    except Untranslated:
        simple=False
    covered=None
    if side=="A":
        try:
            writers["limited"].write(t)
            covered=True
        except Untranslated:
            covered=False
    return [int(exact),int(exact_back),maxerr(orig,truth),maxerr(y,truth),err,rt,
            int(simple),covered,action,float(orig[0]),float(y[0])]


def conflict_evidence(fit, rows):
    keys=fit["chart"]["keys"]
    codes=[{str(j):k[i] for j,k in enumerate(keys)} for i in range(11)]
    # Ordered grid of roots, each assembled by an actual two-leaf SC subtree.
    def subtree(k):
        d=k/10
        eps=0.027 if 0<k<10 else 0.
        return (sc("fuse2", [[d-eps,.1,.2],[d+eps,.8,.7]]).target_vector_7d[-3]+1)/2
    grid=[subtree(k) for k in range(11)]
    def compare(i,j):
        s=density_conflict(grid[i],grid[j])
        native_ha=conflict(codes[i],codes[j])
        return [int(s),int(native_ha),int(abs(i-j)>=5)]
    grid_results=[[compare(i,j) for j in range(11)] for i in range(11)]
    # Oracle bound. Allow the single key to see even the complete grid.
    states=np.arange(3**11,dtype=np.int64)[:,None]//(3**np.arange(11)) % 3
    losses=np.zeros(len(states),dtype=np.int16)
    for i,j in combinations(range(11),2):
        # Slots 0 and 2 oppose one another. Slot 1 is unconstrained.
        losses += (np.abs(states[:,i]-states[:,j])==2) != bool(grid_results[i][j][0])
    # Pair separate same-depth trees. Evaluate in raw units and after a declared grid projection.
    decisions=[]
    for i in range(0,len(rows),2):
        left,right=rows[i][-2:],rows[i+1][-2:]
        a,b=[int(round(v[0]*10)) for v in (left,right)]
        c,d=[int(round(v[1]*10)) for v in (left,right)]
        native_s=density_conflict(left[0],right[0])
        cont=abs(left[1]-right[1])>=float(F(fit["density_cut"]))
        decisions.append([i,int(native_s),int(cont),int(density_conflict(grid[a],grid[b])),
                          int(conflict(codes[c],codes[d])),a,b,c,d])
    return dict(grid=grid_results,best_key_errors=int(losses.min()),
                best_key=states[int(losses.argmin())].tolist(),paired=decisions)


def test(seed, folder):
    src=folder/f"fit_{seed}.json"
    fit=json.loads(src.read_text())
    if fit["seed"]!=seed:
        raise AssertionError("fit/seed mismatch")
    names=fit["measurements"]["names"]
    left,right=fit["fit"]["A"],fit["fit"]["B"]
    writers={}
    for arm,tag in (("full",""),("one","one")):
        a=fit["runs"][arm]
        writers[tag+"A"]=load_writer(a["A"],left,right)
        writers[tag+"B"]=load_writer(a["B"],right,left)
    restricted=fit["runs"]["dyadic"]
    writers["limited"]=load_writer(restricted["A"],left,{k:right[k] for k in restricted["right"]})
    rng=np.random.default_rng([seed,2])
    rows=[]
    probes=set()
    for op in fit["measurements"]["observations"].values():
        for instrument in op.values():
            for x,_ in instrument.values():
                probes.update(tuple(v) for case in x for v in case)
    for side in ("A","B"):
        for depth in (2,4,6):
            unique=set()
            while len(unique)<32:
                t,inp=sample_tree(rng,names[side],depth)
                if t in unique:
                    continue
                unique.add(t)
                for v in inp:
                    key=tuple(i/10000 for i in v)
                    if key in probes:
                        raise AssertionError("reused input")
                    probes.add(key)
                result=test_one(t,inp,side,fit,writers)
                rows.append([side,depth,t,inp,*result])
    return dict(seed=seed, fit_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                columns="side depth tree leaves_in_1e-4 exact_form exact_back native_error target_error cross_error loop_error one_op_covered restricted_forward_covered effects input_density translated_density".split(),
                rows=rows,conflict=conflict_evidence(fit,rows))


if __name__=="__main__":
    dest=Path(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        out=test(seed,Path(sys.argv[1]))
        (dest/f"test_{seed}.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
        print(seed,len(out["rows"]),out["conflict"]["best_key_errors"],flush=True)
