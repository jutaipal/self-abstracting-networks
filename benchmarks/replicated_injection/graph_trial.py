"""Independent source graphs, independent confirmation graphs, unseen sign and topology."""
from pathlib import Path
from time import perf_counter
import csv
import sys
import numpy as np
from graph_writer import Edit, writer, packed, unrestricted_readout

V=24
SIGMA=.22
HIDDEN=("x?*x","x?*diff","diff?*x","diff?*diff")
TASKS=6
MODES=("interior","late","upstream","permuted","pure_noise")


def generate(rng,count,target=False):
    # A path plus random edges, independently relabelled in each graph.
    # Target graphs close the path and have a denser edge distribution.
    chain=np.eye(V,k=1)
    a=(rng.random((count,V,V))<(.17 if target else .035)).astype(float)
    a=np.maximum(np.triu(a,k=1),chain)
    a=a+a.transpose(0,2,1)
    if target:
        a[:,0,-1]=a[:,-1,0]=1.
    ix=np.argsort(rng.random((count,V)),axis=1)
    a=a[np.arange(count)[:,None,None],ix[:,:,None],ix[:,None,:]]
    x=np.clip(rng.normal(scale=.34,size=(count,V)),-1.,1.)
    return a,x


def trial(mode,seed,n_graphs):
    start=perf_counter()
    g=np.random.default_rng([seed,91])
    location=dict(interior="mix",upstream="input",late="out").get(mode,"mix")
    true=Edit(location,str(g.choice(HIDDEN)),float(g.uniform(.45,1.)))
    directions=g.permutation(np.arange(TASKS)%2)
    def draw(stream,count,target=False):
        return generate(np.random.default_rng([seed,stream]),count,target)
    def source(stream,n):
        groups=np.repeat(np.arange(TASKS),n)
        # Prefix within task. Both learning budgets use the same target,
        # signs and held-out graphs, with additional source graphs only.
        a,x=draw(stream,4*TASKS)
        take=np.flatnonzero(np.arange(4*TASKS)%4<n)
        a,x=a[take],x[take]
        twin=true.pair(packed(a,x)).reshape(*x.shape,2)
        y=np.take_along_axis(twin,directions[groups,None,None],axis=-1)[...,0]
        if mode=="pure_noise":
            y=np.zeros_like(y)
        y=y+np.random.default_rng([seed,stream,64]).normal(
            scale=SIGMA,size=(4*TASKS,V))[take]
        if mode=="permuted":
            y=np.random.default_rng([seed,stream,78]).permutation(y,axis=0)
        return a,x,y,groups
    tr,va=source(1,n_graphs),source(2,2)
    aad,xad=draw(3,1,True)
    ate,xte=draw(4,12,True)
    allrows=np.concatenate([tr[1],va[1],xad,xte])
    assert len(np.unique(allrows,axis=0))==len(allrows)
    # Only the alignment of the *training and confirmation* residuals is
    # disturbed in the block permutation. Test labels do not enter any fit.
    train_time=perf_counter()
    recipe=writer(tr,va,seed)
    root=writer(tr,va,seed,sites=("out",))
    readout,w_read,name_read=unrestricted_readout(tr,va,seed)
    expanded,w_ex,name_ex=unrestricted_readout(tr,va,seed,expanded=True)
    end_fit=perf_counter()
    twins=recipe.worlds(ate,xte)
    average=twins.mean(-1)
    zero=np.zeros_like(xte)
    truth=true.pair(packed(ate,xte)).reshape(*xte.shape,2)
    anchors=true.pair(packed(aad,xad)).reshape(*xad.shape,2)
    if mode in ("pure_noise","permuted"):
        truth*=0
        anchors*=0
    noise=np.random.default_rng([seed,261]).normal(scale=SIGMA,size=xad.shape)
    cold=np.broadcast_to(average[:,:,None],truth.shape)
    pred={
        "rollback":np.broadcast_to(zero[:,:,None],truth.shape),
        "one_donor":np.broadcast_to(twins[:,:,[recipe.signs[0]]],truth.shape),
        "output_mean":cold,
        "readout":np.broadcast_to(readout(ate,xte)[:,:,None],truth.shape),
        "expanded":np.broadcast_to(expanded(ate,xte)[:,:,None],truth.shape),
        "one_anchor_graph":np.stack([recipe.few_shot(ate,xte,aad,xad,anchors[...,i]+noise,SIGMA)
                                     for i in range(2)],axis=2),
        "oracle_cold":np.broadcast_to(truth.mean(-1,keepdims=True),truth.shape),
        "oracle_sign":twins,
    }
    # A late additive edit with symmetric signs has zero mean. Verify by execution.
    assert np.max(np.abs(root.cold(ate,xte)))<1e-12
    # Check source-sign assignments on a fresh known-task panel with target topology.
    known=twins[:,:,recipe.signs]
    mu=truth[:,:,directions]
    rare=np.max(np.abs(truth),axis=-1)>1.e-12
    result=dict(mode=mode,seed=seed,graphs=n_graphs,site=true.site,witness=true.feature,
                magnitude=true.magnitude,found=recipe.edit.site,name=recipe.edit.feature,
                strength=recipe.edit.magnitude,activation=int(recipe.gate>0),
                gate=recipe.gate,p=recipe.p,lower=recipe.lower,
                site_hit=int(recipe.edit.site==true.site),witness_hit=int(recipe.edit.feature==true.feature),
                exact=int(recipe.gate>0 and recipe.edit.site==true.site and recipe.edit.feature==true.feature),
                signed=np.mean(np.array(recipe.signs)==directions) if recipe.gate>0 else 0.,
                readout_gate=w_read,expanded_gate=w_ex,readout_name=name_read,expanded_name=name_ex,
                late_gate=root.gate,late_name=root.edit.feature,
                known_mse=np.mean((known-mu)**2),rare=rare.mean())
    for arm,estimate in pred.items():
        err=np.abs(estimate-truth)
        mask=err>.30
        result[arm]=np.mean(err**2)
        result[arm+"_rare"]=np.mean(err[rare]**2) if np.any(rare) else ""
        result[arm+"_cat"]=mask.mean()
        result[arm+"_severity"]=np.mean(err[mask]) if mask.any() else ""
    # Exact conditional identity averaged over opposite hidden signs.
    np.testing.assert_allclose(result["output_mean"]-result["oracle_cold"],
                               np.mean((average-truth.mean(-1))**2),atol=1.e-13)
    return result,[mode,seed,n_graphs,end_fit-train_time,perf_counter()-start]


if __name__=="__main__":
    out=Path(sys.argv[1])
    dev="--pilot" in sys.argv
    seeds=range(32001,32005) if dev else range(33001,33129)
    with out.open("w",newline="") as f, out.with_suffix(".times").open("w",newline="") as times:
        w=None
        timer=csv.writer(times,delimiter="\t",lineterminator="\n")
        timer.writerow(["mode","seed","graphs","fit_s","all_s"])
        for mode in MODES:
            for n in (1,4):
                for seed in seeds:
                    row,elapsed=trial(mode,seed,n)
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=list(row),delimiter="\t",lineterminator="\n")
                        w.writeheader()
                    w.writerow(row)
                    timer.writerow(elapsed)
                f.flush()
                print(mode,n,seed,flush=True)
