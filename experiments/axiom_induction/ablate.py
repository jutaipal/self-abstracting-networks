"""Compare search vocabularies and independently lower fitted operator DAGs."""
import json
import resource
import time
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from san.hasa.math_graph_projector import (
    UniversalMathGraphProjector as Full, GraphOpNode, FiniteRational,
)

OUT = Path(__file__).resolve().parent
SEEDS = [60107,60119,60131,60149]
ARMS = ["full","arithmetic","no_deep","cascade"]
TASKS = ["affine","bilinear","quadratic","radial","sine","saturating","composed",
         "clipped","gate","rare","shuffle"]
TOL = 1e-8


class Arithmetic(Full):
    """Finite dictionary: free constant, variables and all products of two variables."""
    def __init__(self):
        super().__init__(enable_implicit_tier=False,enable_iterative_deepening=False,
                         enable_smooth_residual=False)

    def _build_operator_basis(self,X,tier):
        terms = super()._build_operator_basis(X,"L0_affine")
        if tier!="L0_affine":
            for i in range(X.shape[1]):
                terms.append((f"x{i}^2", X[:,i]*X[:,i], ("square",i)))
        if tier=="L2_bilinear_rational":
            for i in range(X.shape[1]):
                for j in range(i+1,X.shape[1]):
                    terms.append((f"x{i}*x{j}",X[:,i]*X[:,j],("mul",i,j)))
        return terms

    def _fit_global_parity_switch_tier(self,*args,**kwargs):
        return None

    def _fit_context_gate_tier(self,*args,**kwargs):
        return None


def train(arm,X,y):
    if arm in ("arithmetic","cascade"):
        small = Arithmetic().fit_empirical(X,y)
        if arm=="arithmetic" or small.graph.measured_max_err<=TOL*max(1,np.std(y)):
            return small,"arithmetic"
    return Full(enable_iterative_deepening=arm!="no_deep").fit_empirical(X,y),(
        "no_deep" if arm=="no_deep" else "full")


def lower(g):
    """Post-search expansion only. Preserve the original fitted graph and its MDL."""
    nodes,remap = [],{}
    def emit(op,*args,**kw):
        i=len(nodes)
        nodes.append(GraphOpNode(i,op,tuple(args),**kw))
        return i
    def constant(p):
        return emit("const",coeff=FiniteRational(p,1))
    for node in g.nodes:
        args=tuple(remap[i] for i in node.inputs)
        if node.op=="square":
            t=emit("mul",args[0],args[0])
        elif node.op=="scale":
            c=emit("const",coeff=node.coeff or FiniteRational(1,1))
            t=emit("mul",c,args[0])
        elif node.op=="sign":
            step=emit("step",args[0])
            t=emit("add",emit("mul",constant(2),step),constant(-1))
        elif node.op=="implicit_norm2d":
            x,y=args
            s=emit("add",emit("mul",x,x),emit("mul",y,y))
            t=emit("implicit_quad_eq",s,param=0.0,param2=node.param,n_iters=node.n_iters)
        else:
            t=len(nodes)
            nodes.append(replace(node,node_id=t,inputs=args))
        remap[node.node_id]=t
    # The stored description length belongs to the search model. Use this copy only to execute.
    return replace(g,nodes=nodes,root_id=remap[g.root_id])


def fixtures(seed):
    rng=np.random.default_rng(seed)
    X=np.vstack([rng.uniform(-2,2,(192,2)),rng.uniform(-2,2,(256,2)),
                 rng.uniform(2,4,(256,2))*rng.choice([-1,1],(256,2))])
    x,y=X.T
    rare=(x>1.6)&(y<0)
    targets=dict(affine=x-y/2+1,bilinear=x*y,quadratic=1-x*x,
                 radial=np.hypot(x,y),sine=np.sin(x),saturating=x/(1+abs(x)),
                 composed=np.sin(x*y),clipped=np.clip(x,-1,1),
                 gate=x*(y>=0),rare=x/2+2*rare)
    targets["shuffle"]=np.concatenate([rng.permutation(targets["bilinear"][s])
                          for s in (slice(0,192),slice(192,448),slice(448,None))])
    return X,targets,rare


def identical(a,b):
    return np.array_equal(a.view(np.uint64),b.view(np.uint64))


def measure(y,p,scale,rare):
    err=abs(y-p)/scale
    cat=err>1
    return dict(nrmse=float(np.sqrt(np.mean(err**2))),max_error=float(err.max()),
                catastrophic=float(cat.mean()),severity=float(err[cat].mean()) if cat.any() else None,
                rare_n=int(rare.sum()),rare_mae=float(err[rare].mean()) if rare.any() else None)


def anchor_check():
    """Exercise each of the four expansions even if no fitted law uses it."""
    rng=np.random.default_rng(4310)
    x=np.array([0.,-0.,1.,-1.,1e-20,-1e-20,1e-7,-1e-7,1e5,-1e5])
    X=np.vstack([rng.normal(size=(4096,2)),np.column_stack([x,x[::-1]])])
    specs=[("square",0),("var",0),("parity_tree",(0,1)),("implicit_norm2d",0,1,1.0)]
    details=[]
    for s in specs:
        terms=[(s,FiniteRational(-3,5) if s[0]=="var" else FiniteRational(1,1))]
        g=Full()._compile_sparse_terms_to_dag(terms,2,"test",0,X,np.ones(len(X)))
        h=lower(g)
        assert identical(g.eval_batch(X),h.eval_batch(X))
        details.append(dict(spec=s,n=len(X),nodes=[len(g.nodes),len(h.nodes)]))
    return details


def bench():
    start=time.perf_counter()
    anchor=anchor_check()
    records=[]
    times=[]
    rng=np.random.default_rng(99012)
    X,T,_=fixtures(1)
    for arm in ARMS:
        train(arm,X[:192],T["quadratic"][:192])
    for seed in SEEDS:
        X,T,rare=fixtures(seed)
        for name in TASKS:
            y=T[name]
            scale=float(y[:192].std())
            fits={}
            costs={arm:[] for arm in ARMS}
            for rep in range(3):
                for arm in rng.permutation(ARMS).tolist():
                    t=time.perf_counter_ns()
                    m,path=train(arm,X[:192],y[:192])
                    costs[arm].append(time.perf_counter_ns()-t)
                    if rep:
                        assert identical(m.graph.eval_batch(X),fits[arm][0].graph.eval_batch(X))
                    fits[arm]=m,path
            # Only after all decisions on this task, score the untouched inputs.
            base=fits["full"][0].graph.eval_batch(X)
            for arm in ARMS:
                m,path=fits[arm]
                g=m.graph
                h=lower(g)
                p=g.eval_batch(X)
                assert identical(p,h.eval_batch(X))
                row=dict(task=name,seed=seed,arm=arm,path=path,expression=m.math_expression,
                         tier=m.selected_tier,nodes=[len(g.nodes),len(h.nodes)],
                         tags=sorted({v.op for v in g.nodes}),lowered=sorted({v.op for v in h.nodes}),
                         test_changed=int(np.count_nonzero(p[192:]!=base[192:])),
                         holdout_rmse=m.holdout_rmse,scale=scale)
                for key,s in (("id",slice(192,448)),("shift",slice(448,None))):
                    row[key]=measure(y[s],p[s],scale,rare[s] if name=="rare" else np.zeros(256,bool))
                records.append(row)
                times.append(dict(seed=seed,task=name,arm=arm,train_ns=costs[arm]))
                if arm=="full":
                    paired=[[],[]]
                    for _ in range(7):
                        for i in rng.permutation(2):
                            graph=(g,h)[i]
                            t=time.perf_counter_ns()
                            for _ in range(10):
                                graph.eval_batch(X[192:])
                            paired[i].append((time.perf_counter_ns()-t)/10)
                    times[-1]["eval_ns"]=paired
    output=dict(seeds=SEEDS,anchor=anchor,results=records)
    (OUT/"ablation.json").write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")
    resources=dict(python=sys.version.split()[0],numpy=np.__version__,
                   wall_s=time.perf_counter()-start,
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timings=times)
    (OUT/"timings.json").write_text(json.dumps(resources,allow_nan=False)+"\n")
    print("Finished",len(records),"fits in",resources["wall_s"])


if __name__=="__main__":
    bench()
