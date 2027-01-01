"""Exact additive basis search on the SAN research ledger. See IDEA_BASIS.md."""
import argparse
import csv
import hashlib
import json
import math
import zlib
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from attribution import Ledger, digest
from idea_codec import (CODES, check, price, learn_merge, encode, recompose, read_stream)
from san.hasa.urhasa.terms import Language, Op
from san.hasa.urhasa.writer import learn

ROOT = Path(__file__).resolve().parent
SHA = "e278b3c7024e48da65b3bb9ac6c8f143227fa19810c7873bb8aff1e8ee34c4a7"
SEEDS = (271828,314159,161803)
BUDGET = 100000


def order(s):
    return len(s),sorted(s)


def inputs(book):
    previous=json.loads((ROOT/"preamble_results.json").read_text())
    check(digest(book.data)==SHA==previous["ledger_sha256"],"ledger version")
    with (ROOT/"idea_features.tsv").open() as f:
        codes=list(csv.DictReader(f,delimiter="\t"))
    check([x["id"] for x in codes]==list(book.rows),"codebook alignment")
    scope={g:book.compose(g) for g in previous["scope"]}
    return codes,scope


def feature_table(codes, scope, fine):
    ids=set().union(*scope.values())
    out={}
    for x in codes:
        if x['id'] not in ids or not x["actions"]:
            continue
        parts=x["actions"].split(",")
        if fine:
            parts+=x["qualifiers"].split(",")
        check("" not in parts and len(parts)==len(set(parts)), "feature list")
        out[x["id"]]=frozenset(parts)
    return out


def mask(s):
    return sum(1<<x for x in s)


def synthesize(target, candidates, cap):
    """Native urH-ASA bottom-up search. Constants are anonymous bit sets.
    There are no variables in a closed union program, so the empty tuple is
    the whole assignment space. One join plus two leaves has cost three.
    """
    goal=Language("target",(Op("out",0,lambda:target),))
    ops=tuple(Op("p"+str(i),0,lambda v=x:v) for i,x in sorted(candidates.items()))
    lang=Language("positive",ops+(Op("merge",2,lambda a,b:a|b),))
    writer=learn(goal,lang,symbols=lambda arity:(),max_ops=2*cap-1,budget=BUDGET,rounds=0)
    stage=writer.history[-1]
    check(not stage.exhausted,"writer budget exhausted")
    if writer.missing:
        return None
    expr=writer.write(("out",))
    check(lang.evaluate(expr)==target,"invalid synthesis")
    def visit(t):
        if t[0]=="merge":
            return visit(t[1])|visit(t[2])
        return {int(t[0][1:])}
    return dict(term=expr,ids=sorted(visit(expr)),attempts=stage.attempts)


def record_basis(signatures):
    """An observed set is forced iff its proper observed subsets miss a member."""
    irreducible=[]
    recipes={}
    witnesses={}
    for i,s in enumerate(signatures):
        smaller={j:mask(t) for j,t in enumerate(signatures) if t<s}
        missing=s-frozenset().union(*(signatures[j] for j in smaller))
        # No exact positive expression needs more leaves than the target size.
        proof=synthesize(mask(s),smaller,len(s))
        check(bool(missing)==(proof is None),"irreducibility mismatch")
        if missing:
            irreducible.append(i)
            witnesses[i]=sorted(missing)
        else:
            rule=synthesize(mask(s),{j:v for j,v in smaller.items() if j in irreducible},len(s))
            check(rule is not None, "no reconstruction")
            recipes[i]=rule
    return dict(n=len(irreducible),ids=irreducible,missing_from_smaller=witnesses,recipes=recipes)


def reduce_constraints(covers):
    """Every positive feature/output cell must have a selected provider.
    A clause containing another clause is redundant.
    """
    providers=defaultdict(set)
    for j,cells in enumerate(covers):
        for cell in cells:
            providers[cell].add(j)
    witness={}
    for cell in sorted(providers):
        witness.setdefault(frozenset(providers[cell]),cell)
    clauses=sorted((s for s in witness if not any(t<s for t in witness)),key=order)
    return clauses,[witness[s] for s in clauses]


def components(clauses):
    todo=list(clauses)
    while todo:
        comp=[todo.pop()]
        while True:
            vertices=frozenset().union(*comp)
            more=[r for r in todo if r&vertices]
            if not more:
                break
            comp+=more
            todo=[r for r in todo if r not in more]
        yield sorted(comp,key=order)


def discovery(covers):
    # First propagate genuinely forced records, then let the native writer
    # search the remaining incidence components BEFORE dominance reduction.
    need=set().union(*covers)
    candidates={p:frozenset(j for j,c in enumerate(covers) if p in c) for p in need}
    mandatory=set().union(*(s for s in candidates.values() if len(s)==1))
    residual={s for s in candidates.values() if not s&mandatory}
    chosen=set(mandatory)
    runs=[]
    for comp in components(sorted(residual,key=order)):
        words={i:mask({k for k,c in enumerate(comp) if i in c})
               for i in set().union(*comp)}
        proof=synthesize((1<<len(comp))-1,words,min(8,len(comp)))
        check(proof is not None,"no component solution")
        runs.append(dict(**proof,clauses=[sorted(s) for s in comp]))
        chosen.update(proof["ids"])
    check(set().union(*(covers[i] for i in chosen))==need,"writer missed a cell")
    # Independent lower bound and complete factorisation of the tie set.
    clauses,witness=reduce_constraints(covers)
    check(len(clauses)==len(chosen) and sum(map(len,clauses))==len(set().union(*clauses)),
          "need a general packing solver for a changed ledger")
    return dict(minimum=len(chosen),forced=sorted(mandatory),writer=sorted(chosen),search=runs,
                n_minima=math.prod(map(len,clauses)),
                certificate=[dict(cell=p,options=sorted(s)) for s,p in zip(clauses,witness)])


def unrestricted(target, allowed, extract):
    """Sensitivity. Match a set cover to a disjoint packing, checking both as integers."""
    if extract:
        # Any factor can be enlarged to the intersection of every target using it.
        # This preserves its required cells and never adds an unsupported one.
        possible=set()
        for x in target:
            possible.update([x]+[x&y for y in possible if x&y])
        allowed=sorted(possible,key=order)
    covers=[frozenset((g,j) for g,s in enumerate(target) if a<=s for j in a) for a in allowed]
    clauses,witness=reduce_constraints(covers)
    mat=np.array([[int(i in s) for i in range(len(allowed))] for s in clauses],float)
    use=milp(np.ones(len(allowed)),integrality=1,bounds=Bounds(0,1),
             constraints=LinearConstraint(mat,1,np.inf))
    pack=milp(-np.ones(len(clauses)),integrality=1,bounds=Bounds(0,1),
              constraints=LinearConstraint(mat.T,0,1))
    check(use.success and pack.success,"incomplete MILP")
    support=[i for i,v in enumerate(use.x) if v>.5]
    cert=[witness[i] for i,v in enumerate(pack.x) if v>.5]
    cells={(g,t) for g,x in enumerate(target) for t in x}
    check(len(support)==len(cert) and all(len(set(cert)&c)<=1 for c in covers)
          and set().union(*(covers[i] for i in support))==cells,"inexact packing or cover")
    return dict(n=len(cert),packing=cert,generators=[sorted(allowed[i]) for i in support])


def attribution(choices, costs, owners, preference=None):
    """Value per template is split equally across its recorded uses.
    Within a use, each distinct supplying actor shares that use once.
    This is the Shapley value of fixed, weighted OR games over the suppliers.
    No record repetition bonus. All equal-cost choices receive equal weight.
    """
    actors=sorted({a for routes in owners for pairs in routes.values() for _,a in pairs})
    by_item=[]
    for i,routes in enumerate(owners):
        credit=Counter()
        for pairs in routes.values():
            suppliers=set(a for _,a in pairs)
            if preference:
                preferred={a for k,a in pairs if k in preference}
                suppliers=preferred or suppliers
            for a in suppliers:
                credit[a]+=F(costs[i],len(routes)*len(suppliers))
        by_item.append(credit)
    total=sum(costs[block[0]] for block in choices)
    out={}
    for a in actors:
        z=[[by_item[i][a] for i in block] for block in choices]
        low=sum(map(min,z))
        high=sum(map(max,z))
        mean=sum(sum(v,F(0))/len(v) for v in z)
        out[a]=dict(bits=float(mean),exact_bits=str(mean),pct=100*float(mean)/total,
                    min_pct=100*float(low)/total,max_pct=100*float(high)/total)
    check(sum(F(x["exact_bits"]) for x in out.values())==total,"bit conservation")
    return out


def fit(book,scope,codes,fine,rule):
    views=feature_table(codes,scope,fine)
    vocab=sorted(set().union(*views.values()))
    names=list(scope)
    rows={i:frozenset(vocab.index(t) for t in v) for i,v in views.items()}
    signatures=sorted(set(rows.values()),key=order)
    donors=[[i for i,v in rows.items() if v==s] for s in signatures]
    routes=[frozenset(j for j,g in enumerate(names) if scope[g]&set(ids)) for ids in donors]
    maps=list(zip(signatures,routes))
    target=[frozenset().union(*(v for i,v in rows.items() if i in scope[g])) for g in names]
    expected={g:[vocab[t] for t in sorted(v)] for g,v in zip(names,target)}
    covers=[frozenset(product(gs,s)) for s,gs in maps]
    proof=discovery(covers)
    choices=[x["options"] for x in proof["certificate"]]
    strict=record_basis(signatures)
    free=unrestricted(target,signatures,False)
    latent=unrestricted(list(rows.values()),[],True)
    # Contributors first enter here, after signature construction and discovery.
    owners=[{j:[(i,book.rows[i]["actor"]) for i in ids if i in scope[names[j]]]
             for j in routes[k]} for k,ids in enumerate(donors)]
    n,g=len(vocab),len(names)
    table=[dict(index=i,actions=[vocab[t] for t in sorted(x)],records=donors[i],
                roles={key:[book.rows[key]["actor"],book.rows[key]["role"]] for key in donors[i]},
                outputs=[names[j] for j in sorted(gs)]) for i,(x,gs) in enumerate(maps)]
    scores={}
    streams={}
    for mode in CODES:
        report={}
        if mode=="literal":
            selected=[]
        else:
            costs=[price(s,gs,n,g,mode) for s,gs in maps]
            best=[[i for i in c if costs[i]==min(costs[t] for t in c)] for c in choices]
            selected=sorted(x[0] for x in best)
            report.update(optimal_options=best,model_count=math.prod(map(len,best)),prices=costs,
                          credit=attribution(best,costs,owners))
            for label,roles in [("proposal_priority",{"proposal","objective","question","criterion",
                                     "constraint","formulation","experiment_request","commission"}),
                                ("delivery_priority",{"implementation","formalisation","experiment",
                                      "measurement","counterexample","algebraic_proof","experiment_design"})]:
                prefer={i for i in rows if book.rows[i]["role"] in roles}
                report[label]=attribution(best,costs,owners,prefer)
        items=[maps[i] for i in selected]
        data,cost=encode(vocab,names,rule,items,mode,target)
        if mode!="literal":
            check(cost["variable_bits"]==sum(costs[i] for i in selected),"bit price mismatch")
        check(recompose(data)==expected,"SC output mismatch "+mode)
        check(read_stream(data)[:2]==(vocab,names),"names")
        scores[mode]={**report,**cost,"representative":selected}
        streams[mode]=data
    winner=min(CODES[:-1],key=lambda k:scores[k]["model_bits"])
    best=scores[winner]
    # Preamble-only coverage: credit only original seed records, with their documented routes.
    header={"rewire","draft","edits","sc_objective","prior"}
    actual=set().union(*covers)
    seed={(j,t) for j,g in enumerate(names) for i in scope[g]&header for t in rows.get(i,())}
    # Leave an entire output out. The held-out answer is used ONLY as an oracle
    # upper bound on exact positive transfer. No transferred recipe is inferred.
    transfer={}
    for j,name in enumerate(names):
        available=[s for s,u in maps if u-{j} and s<=target[j]]
        recovered=set().union(*available)
        transfer[name]=dict(hit=len(recovered),total=len(target[j]),
                            missed=[vocab[i] for i in sorted(target[j]-recovered)])
    out=dict(records=list(rows),n_records=len(rows),n_distinct=len(signatures),vocab=vocab,
             n_features=n,groups=names,targets=expected,features_active=len(actual),seed_hits=len(seed),
             positive=proof,strict=strict,unrestricted_reuse=free,arbitrary_fragments_per_record=latent,
             candidates=table,codecs=scores,best_structural=winner,oracle_other_groups=transfer)
    return out,streams[winner]


def null_minimum(features, scope):
    # Preserve a record's full occurrence vector when moving a feature set.
    bundles=defaultdict(set)
    for i,x in features.items():
        bundles[x].update(g for g,r in scope.items() if i in r)
    covers=[frozenset(product(gs,s)) for s,gs in bundles.items()]
    clauses,_=reduce_constraints(covers)
    selected=set()
    for comp in components(clauses):
        if len(comp)==1:
            selected.add(min(comp[0]))
            continue
        idx=sorted(set().union(*comp))
        mat=np.array([[i in c for i in idx] for c in comp],dtype=float)
        z=milp(np.ones(len(idx)),integrality=1,bounds=Bounds(0,1),
               constraints=LinearConstraint(mat,1,np.inf))
        check(z.success and abs(z.fun-round(z.fun))<1e-6,"null solution")
        selected.update(i for i,v in zip(idx,z.x) if v>.5)
    check(set().union(*(covers[i] for i in selected))==set().union(*covers),"null coverage")
    return len(selected)


def random_control(views,scope,observed):
    strata=defaultdict(list)
    for i,v in views.items():
        strata[len(v)].append(i)
    check(null_minimum(views,scope)==observed,"alternate solver")
    trials=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for replicate in range(32):
            moved={}
            for keys in strata.values():
                moved.update({key:views[other] for key,other in zip(keys,rng.permutation(keys))})
            check(Counter(moved.values())==Counter(views.values()) and
                  all(len(moved[i])==len(views[i]) for i in views),"broken shuffle")
            trials.append([seed,replicate,null_minimum(moved,scope)])
    vals=[x[-1] for x in trials]
    return dict(raw=trials,mean=sum(vals)/len(vals),low=min(vals),high=max(vals),
                at_most_observed=sum(x<=observed for x in vals),at_least_observed=sum(x>=observed for x in vals))


def build(fine, book, codes, scope, rule):
    from idea_credit import shapley
    out,stream=fit(book,scope,codes,fine,rule)
    views=feature_table(codes,scope,fine)
    actors={i:r["actor"] for i,r in book.rows.items()}
    out["table_mdl"]=shapley(views,scope,actors)
    all_groups={g:book.compose(g) for g in book.outputs}
    out["all_groups_table_mdl"]=shapley(feature_table(codes,all_groups,fine),all_groups,actors)
    out["control"]=random_control(views,scope,out["positive"]["minimum"])
    # Names are metadata. Swapping them must leave the observed incidence unchanged.
    shifted={i:("Gemini" if a=="JT" else "JT" if a=="Gemini" else a) for i,a in actors.items()}
    other=shapley(views,scope,shifted)
    check(other["full_stream"]==out["table_mdl"]["full_stream"] and
          other["credit"]["JT"]==out["table_mdl"]["credit"]["Gemini"],"label dependence")
    out["actor_swap_preserves_table"]=True
    return out,stream


def run(cache=None,write=False):
    book=Ledger()
    codes,scope=inputs(book)
    if cache:
        raw,n=book.check_sources(cache)
        for k,v in raw.items():
            b=v.encode()
            check(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==book.sources[k]["blob"],"source pin")
        print("Verified source files and spans",len(raw),n)
    rule=learn_merge()
    report=dict(base="64472256eb0f46cc5721f37b369b3b6187ebce35",ledger_sha256=SHA,
                reading_sha256=hashlib.sha256((ROOT/"idea_features.tsv").read_bytes()).hexdigest(),
                merge_rule=rule,writer_budget=BUDGET)
    def save(name,raw):
        path=ROOT/name
        if write:
            path.write_bytes(raw)
        else:
            check(raw==path.read_bytes(),"replay "+name)
    for fine,name in [(False,"broad"),(True,"detailed")]:
        q,stream=build(fine,book,codes,scope,rule)
        report[name]=q
        save("ideas_"+name+".bin",stream)
        print(name,q["positive"]["minimum"],q["control"]["mean"],q["table_mdl"]["all_minus_empty"])
    # Prices for a literal side channel. The scientific plans never read it.
    # Keep the entire input rather than claim that a checksum generates a claim.
    for key,path in [("ledger","attribution.json"),("annotations","idea_features.tsv")]:
        b=(ROOT/path).read_bytes()
        payload=zlib.compress(b,9)
        check(zlib.decompress(payload)==b,"literal replay")
        report[key+"_literal"]=dict(bytes=len(b),zlib9_bytes=len(payload))
    save("idea_results.json",(json.dumps(report,sort_keys=True,indent=1,ensure_ascii=False)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    run(a.cache,a.write)
