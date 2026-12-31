"""Independent transfer diagnostics on the original G11 and G12 generators."""
from itertools import product, combinations
from pathlib import Path
from time import process_time_ns as clock
import ctypes as C
import json
import sys
import numpy as np

from context import Expr, GranularLibrary, GranularMacro, GraphBatch, GraphInstance, evaluate_expr
from pilot import write, dump
import sgl
import terrain
from granularity_abstraction.granularity_tasks import oracle_bridge_3hop_1231, oracle_even_parity

native = sgl.native
native.machine.argtypes = [C.POINTER(sgl.Row), C.c_int, C.c_void_p, C.c_int,
                           C.POINTER(C.c_int), C.c_int, C.c_void_p]


def run_machine(data, raw, cap, score=False):
    assert len(raw)%10 == 0 and (not score or len(raw)==10)
    stat = (C.c_int*3)(cap,0,0)
    out = np.zeros(len(data))
    idx = native.machine(data,len(data),raw,len(raw)//10,stat,int(score),out.ctypes.data)
    if idx < -1 or (score and idx < 0):
        raise RuntimeError("iteration or scoring budget failure")
    return raw[idx*10:idx*10+10] if idx>=0 else b"", cap-stat[0], stat[1], out


def programs(lib):
    # Full finite primitive products. Pair abstraction shortens syntax only.
    # n=neighbour, a=state 1, x,y=exclude that register.
    inst = []
    for i in range(4):
        for letter in product("naxy",repeat=i):
            txt = "".join(letter)
            length = i
            # Only a can fill a colour argument. x/y are not colours!
            if lib:
                assert sgl.expansions(lib)["0"] == "n?" and len(lib)==1
                length = i-txt.count("na")
            for src,dst in product(range(2),repeat=2):
                inst.append((length, bytes([src,dst])+txt.encode().ljust(3,b"\0")))
    # Bucket by total token count, then total expanded size, then generation order.
    buckets = {}
    for k,p in inst:
        for l,q in inst:
            buckets.setdefault((k+l,len(p[2:].rstrip(b"\0"))+len(q[2:].rstrip(b"\0"))),[]).append(p+q)
    return b"".join(b"".join(buckets[k]) for k in sorted(buckets))


def decode(code):
    return [(code[i], code[i+1], code[i+2:i+5].rstrip(b"\0").decode()) for i in (0,5)]


def compile_pair(code):
    # SAN simultaneous pair result with the second write reading the first.
    slot = Expr("slot",(),0)
    regs = [Expr("fst",(slot,)),Expr("snd",(slot,))]
    for src,dst,ops in decode(code):
        v = regs[src]
        for op in ops:
            if op=="n":
                v = Expr("nbr_any",(v,))
            elif op=="a":
                v = Expr("mul",(v,Expr("eq_state",(),1)))
            else:
                v = Expr("and_not",(v,regs["xy".index(op)]))
        regs[dst] = Expr("or",(regs[dst],v))
    body = Expr("pair",tuple(regs))
    lib = GranularLibrary()
    lib.macros["P"] = GranularMacro("P",body,1,2+sum(len(x[2]) for x in decode(code)),
                                    code.count(b"n"),is_pair_endo=True)
    init = Expr("pair",(Expr("seed"),Expr("zeros")))
    ans = Expr("fst",(Expr("fixpoint",(init,),"P"),))
    return Expr("sum",(Expr("mul",(ans,Expr("node_feat",(),0))),)),lib


def score_pair(code, batch):
    root, lib = compile_pair(code)
    return evaluate_expr(root,batch,lib=lib,max_fix_steps=2*batch.max_graph_nodes+1)


def metrics(y,pred):
    if pred is None:
        return {"rmse":None,"errors":None,"cat":None}
    e = np.abs(y-pred)
    return {"rmse":float(np.sqrt(np.mean(e**2))),"errors":int((e>1.e-8).sum()),
            "cat":int((e>2).sum())}


def audit_pair(code):
    # Exhaust every labelled edge subset and allowed-state mask at a fixed seed.
    # Superincreasing positive weights encode the returned set uniquely.
    edges = list(combinations(range(5),2))
    errors = 0
    first = None
    for m in range(16):
        z = np.array([1]+[(m >> j)&1 for j in range(4)])
        gs = [GraphInstance(5,[e for j,e in enumerate(edges) if b>>j & 1],z,0,
                            (2.**np.arange(5))[:,None]) for b in range(1024)]
        y = np.array([oracle_even_parity(g) for g in gs])
        pred = run_machine(sgl.pack(gs),code,10**8,True)[-1]
        np.testing.assert_array_equal(pred,score_pair(code,GraphBatch.from_instances(gs)))
        bad = np.flatnonzero(y!=pred)
        errors += len(bad)
        if len(bad) and first is None:
            i = bad[0]
            first = dict(mask=m,edges=gs[i].edges,truth=y[i],prediction=pred[i])
    return dict(errors=errors,n=16384,first_error=first)


def arrays(t):
    return (sgl.pack(t.train_batch.instances,t.y_train),sgl.pack(t.val_batch.instances,t.y_val))


def main(path):
    frozen = json.loads((path/"frozen.json").read_text())
    libs = {k:tuple(map(tuple,v)) for k,v in frozen["menus"].items()}
    parity, bridge = terrain.old_tasks()
    out, detail, timings = [], {}, {}
    # Retrieve independent one-pass labels for the OOD batch.
    def cap(g):
        return oracle_bridge_3hop_1231(g,1)
    def cap_batch(batch):
        y = []
        for i in range(batch.n_graphs):
            a,b = batch.graph_offsets[i:i+2]
            row,col = batch.adj[a:b,a:b].nonzero()
            g = GraphInstance(int(b-a),[(int(u),int(v)) for u,v in zip(row,col) if u<v],
                batch.node_states[a:b],int(batch.seed_indices[i]-a),batch.node_feats[a:b])
            y.append(cap(g))
        return np.array(y)
    for batch,y in ((bridge.train_batch,bridge.y_train),(bridge.val_batch,bridge.y_val),
                    (bridge.test_id_batch,bridge.y_test_id)):
        np.testing.assert_allclose(y,cap_batch(batch),rtol=0,atol=1.e-8)
    cap_y = cap_batch(bridge.test_ood_batch)
    assert np.all(abs(cap_y-bridge.y_test_ood)>.25)
    tr,va = arrays(bridge)
    for name in ["stop","pair","nested","atom_prior"]:
        m = sgl.Menu(libs[name],sgl.train_prior(frozen["source_solutions"]) if name=="atom_prior" else None)
        for world, y, oracle in [("repeat",bridge.y_test_ood,bridge.oracle_fn),("once",cap_y,cap)]:
            for active in [False,True]:
                seen = []
                def ask(g):
                    lo, hi = bridge.query_spec.n_nodes_range
                    assert lo <= g.n_nodes <= hi and g.node_feats.shape == (g.n_nodes, 1)
                    label = oracle(g)
                    seen.append(dict(states=g.node_states.tolist(),label=label,
                                     seed=g.seed,edges=g.edges,features=g.node_feats.tolist()))
                    return label
                a = sgl.solve(m,tr,va,ask if active else None,18000,
                              spec=bridge.query_spec)
                pred = sgl.evaluate(a.script,a.repeat,m.lib,bridge.test_ood_batch) if a.script else None
                tag = f"G12/{world}/{name}/{int(active)}"
                out.append(dict(tag=tag,**vars(a),**metrics(y,pred)))
                detail[tag] = dict(witness=seen,truth=y.tolist(),
                                   prediction=None if pred is None else pred.tolist())
    tr,va = arrays(parity)
    a = sgl.solve(sgl.Menu(),tr,va,None,10**7)
    out.append(dict(tag="G11/one_register",**vars(a),**metrics(parity.y_test_ood,
        sgl.evaluate(a.script,a.repeat,(),parity.test_ood_batch) if a.script else None)))
    audit = {}
    null_y = np.random.default_rng(terrain.OLD_SEED).permutation(parity.y_train)
    for name in ("stop","pair"):
        start = clock()
        raw = programs(libs[name])
        timings[name+"_build"] = clock()-start
        assert len(raw)==1156000
        for budget in (4200,30000,5000000):
            start = clock()
            code,work,trials,_ = run_machine(tr,raw,budget)
            tag = f"G11/{name}/{budget}"
            pred = None
            state = "budget"
            if code:
                trycode,used,_,_ = run_machine(va,code,budget-work)
                work += used
                if trycode:
                    state = "accepted"
                    timings[tag] = clock()-start
                    pred = score_pair(code,parity.test_ood_batch)
                    if code.hex() not in audit:
                        audit[code.hex()] = audit_pair(code)
                    detail[tag] = dict(instructions=decode(code),truth=parity.y_test_ood.tolist(),
                                       prediction=pred.tolist())
                else:
                    state = "veto_or_budget"
            answer = sgl.Answer(script=code.hex(),repeat=True,work=work,trials=trials,
                                 calls=-1,rollbacks=-1,status=state)
            out.append(dict(tag=tag,**vars(answer),**metrics(parity.y_test_ood,pred)))
        bad,spent,count,_ = run_machine(sgl.pack(parity.train_batch.instances,null_y),raw,5000000)
        detail["permutation_"+name] = dict(match=bool(bad),work=spent,attempts=count)
    dump(path/"audit.json",audit)
    dump(path/"challenge_predictions.json",detail)
    dump(path/"register_cpu_ns.json",timings)
    write(path/"challenges.tsv",out)
    for r in out:
        print(r["tag"], r["status"],r["script"],r["repeat"],r["work"],r["trials"],r["errors"])
    print(audit)


if __name__=="__main__":
    main(Path(sys.argv[1]))
