"""Equivalence, precision boundaries and an illustrative CPU microbenchmark."""
import csv
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from batched_ir import compile_recipe,lower,ir
from graph_trial import generate
from graph_writer import Edit,Recipe,BASE,NAMES,SITES,MAGNITUDES,packed


def check():
    rng=np.random.default_rng(80103)
    cases=[generate(rng,5,True)]
    x=rng.integers(-2000,2000,size=(7,16)).astype(float)
    x[0,3]=.5
    a=rng.integers(0,2,size=(*x.shape,x.shape[1])).astype(float)
    a[:,0,:]=0
    # Avoid computed mask ties in the bulk comparison. Check a tie separately.
    x[1:]+=rng.uniform(-.1,.1,size=x[1:].shape)
    x[0,4:]+=rng.uniform(-.1,.1,size=x[0,4:].shape)
    cases.append((a,x))
    weighted=rng.uniform(0.,.85,(6,17,17))
    weighted[:,0,:]=0.
    cases.append((weighted,rng.normal(size=(6,17))))
    rows=[]
    for case,(a,x) in enumerate(cases):
        graph=packed(a,x)
        for site in SITES:
            for f in NAMES:
                for m in MAGNITUDES:
                    edit=Edit(site,f,m)
                    expected=edit.pair(graph).reshape(*x.shape,2)
                    fn=compile_recipe(Recipe(edit,(),.625,0.,None))
                    result=fn(a,x)
                    err=np.abs(result-.625*expected)
                    np.testing.assert_allclose(result,.625*expected,rtol=1.e-10,atol=1.e-8)
                    rows.append([case,site,f,m,err.max()])
                    off=edit.program(1,rollback=True)
                    rollback=lower(BASE,off)
                    assert rollback.outputs[0]==rollback.outputs[1]
                    zero=compile_recipe(Recipe(edit,(),0.,0.,None))
                    np.testing.assert_array_equal(zero(a,x),np.zeros_like(expected))
    z=ir.InputField()
    try:
        lower(ir.UnaryOp("tanh_x",z))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("accepted an unsupported operator")
    edge=Edit("mix","diff?",.5)
    try:
        lower(edge.program(1))(np.zeros((1,2,2)),np.array([[.5,0.]]))
    except ArithmeticError as exc:
        assert "threshold" in str(exc)
    else:
        raise AssertionError("failed open on a threshold")
    shadow=ir.LetStage("h",z,ir.LetStage("h",ir.UnaryOp("sq",ir.VarRef("h")),ir.VarRef("h")))
    ast=ir.LetStage("h",z,ir.BinaryOp("mul",shadow,ir.VarRef("h")))
    np.testing.assert_allclose(lower(ast)(a,x)[...,0],ir.execute_program(ast,graph).value.reshape(x.shape))
    with Path("results/batch_ir.tsv").open("w",newline="") as fp:
        w=csv.writer(fp,delimiter="\t",lineterminator="\n")
        w.writerow(["case","site","feature","magnitude","max_error"])
        w.writerows(rows)
    print(len(rows),"paired executions",max(row[-1] for row in rows))


def direct(a,x):
    # Matched hand-written reference for this single recipe. No compiler.
    m=(a@x[...,None])[...,0]/np.maximum(1.,a.sum(-1))
    z=.71023*x*((x-m)>.5)
    sq=lambda v:np.clip(v,-1e3,1e3)**2
    return .725*(np.stack([sq(m+z),sq(m-z)],-1)-sq(m)[...,None])


def measure():
    recipe=Recipe(Edit("mix","diff?*x",.71023),(),.725,0.,None)
    fn=compile_recipe(recipe)
    with Path("results/batch_ir.times").open("w",newline="") as fp:
        w=csv.writer(fp,delimiter="\t",lineterminator="\n")
        w.writerow(["seed","batch","nodes","iteration","method","calls","seconds_per_call","cpu_per_call"])
        for n in (1,12,48,96):
            a,x=generate(np.random.default_rng(80104),n,True)
            def individual(a,x):
                return np.concatenate([recipe.worlds(a[i:i+1],x[i:i+1]) for i in range(len(x))])
            fns={"packed":recipe.worlds,"individual":individual,"batch":fn,"direct":direct}
            ref=recipe.worlds(a,x)
            for method in fns.values():
                np.testing.assert_allclose(method(a,x),ref,rtol=1.e-12,atol=1.e-12)
            times={k:[] for k in fns}
            for j in range(7):
                for key in list(fns)[::1 if j%2==0 else -1]:
                    calls=32 if key in ("batch","direct") else 1
                    cpu=process_time()
                    start=perf_counter()
                    for _ in range(calls):
                        fns[key](a,x)
                    dt=(perf_counter()-start)/calls
                    spent=(process_time()-cpu)/calls
                    times[key].append(spent)
                    w.writerow([80104,n,x.shape[1],j,key,calls,dt,spent])
            vals=[np.median(times[k])*1e3 for k in fns]
            print(n,*vals)


if __name__=="__main__":
    check()
    measure()
