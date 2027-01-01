"""Independent calculations, support, simulation pairing and decision invariants."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

from bench import (PeelerComparison, catalog, transfers, panels, evidence, evaluate,
                   simulate, stress, fresh, decide_augmented)
from san.hasa.innovation_response import decide_innovations, _series, TERMS


def independent(parts,edge):
    # Explicit intercept columns and least-squares design, then covariance.
    samples = []
    lhs,rhs = [],[]
    for s,d,x,y in parts:
        m = (s==edge[0])&(d==edge[1])
        x,y = x[m],y[m]
        X = np.column_stack([x,np.ones(len(x))])
        r = y-X@np.linalg.lstsq(X,y,rcond=None)[0]
        lhs.append(r[1:])
        rhs.append(r[:-1])
        samples.append((x,y))
    rho = np.clip(np.linalg.lstsq(np.concatenate(rhs)[:,None],np.concatenate(lhs),rcond=None)[0][0],-.995,.995)
    matrices,responses = [],[]
    for j,(x,y) in enumerate(samples):
        if abs(rho)>=.2:
            x,y = x[1:]-rho*x[:-1],y[1:]-rho*y[:-1]
        matrices.append(np.column_stack([x,np.tile(np.eye(3)[j],(len(x),1))]))
        responses.append(y)
    X,y = np.vstack(matrices),np.concatenate(responses)
    beta = np.linalg.lstsq(X,y,rcond=None)[0]
    df = len(y)-X.shape[1]
    var = np.linalg.inv(X.T@X)[0,0]*np.sum((y-X@beta)**2)/df
    v = _series(samples)
    np.testing.assert_allclose([rho,beta[0],var,df],[v["rho"],v["slope"],v["variance"],v["dof"]],
                               rtol=1e-9,atol=1e-12)
    return beta[0],var,df


def invariant(p):
    parts = p[:3]
    call,info,coeff = decide_innovations(*parts)
    prior,_,baseline = decide_augmented(*parts)
    assert info["prior"]==prior and all(np.array_equal(v,baseline[k]) for k,v in coeff.items())
    stats = info["contrasts"]
    b,v,n = independent(parts,(0,0))
    for k,edge in zip(TERMS,((1,0),(0,1)),strict=True):
        c,w,m = independent(parts,edge)
        df = (v+w)**2/(v*v/n+w*w/m)
        prob = 2*t.sf(abs(b-c)/np.sqrt(v+w),df)
        np.testing.assert_allclose([df,prob],[stats[k]["df"],stats[k]["p"]],rtol=1e-8,atol=1e-13)
    for j in (0,1):
        flipped = [tuple(1-v if i==j else v for i,v in enumerate(row)) for row in parts]
        alt,h,_ = decide_innovations(*flipped)
        assert alt==call
        for name in TERMS:
            np.testing.assert_allclose(h["contrasts"][name]["p"],stats[name]["p"],atol=1e-12)
    swap,h,_ = decide_innovations(*[(d,s,x,y) for s,d,x,y in parts])
    assert swap==dict(source="detector",detector="source").get(call,call)
    assert h["contrasts"]["source"]==stats["detector"] and h["contrasts"]["detector"]==stats["source"]
    for bad in ([(s,s,x,y) for s,d,x,y in parts],[(s,d,x*0,y) for s,d,x,y in parts]):
        assert decide_innovations(*bad)[0]=="unidentified"


def pairing(p,i,site):
    peeler = PeelerComparison(p[0],evidence(p[:3]))
    it = fresh(p,i)
    key,ctrl,_,_ = next(it)
    scale = np.std(p[0][2])
    seed = key[1]
    rng = np.random.default_rng(seed)
    for s,d,x,y in ctrl:
        np.testing.assert_allclose(y-.25*x/scale,rng.standard_normal(len(x)),atol=1e-12)
    # Reuse the topology across interventions, then reproduce the first
    # outcome from a fresh simulation, with no inherited recovery state.
    before = evaluate(site,peeler,key,ctrl,None,None)
    changed = 0
    for _ in range(6):
        k,data,_,_ = next(it)
        assert k[1]==seed
        for (s,d,x,y),base in zip(data,ctrl,strict=True):
            a = (1-2*s) if k[2] in ("source","both") else 0
            b = (1-2*d) if k[2] in ("detector","both") else 0
            np.testing.assert_allclose(y-base[-1],k[3]*(a+b)*x/scale,atol=1e-12)
        invariant(data)
        row = evaluate(site,peeler,k,data,None,None)
        s,d,x,y = data[3]
        alt = evaluate(site,peeler,k,data[:3]+[(s,d,x*5,-y+20)],None,None)
        assert row[:13]==alt[:13] and row[15:]==alt[15:]
        if row[7]!="unresolved":
            assert row[14]!=alt[14]
            changed += 1
        assert row==evaluate(site,peeler,k,simulate(p,k[2],k[3],seed),None,None)
    assert changed>0
    assert before==evaluate(site,peeler,key,simulate(p,"common",0.,seed),None,None)
    return changed


def main():
    reg,frames = catalog()
    out = {}
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        p = panels([frames[k] for k in keys],"concurrent")
        invariant(p)
        invariant(stress(p,"ar97",334000+10000*i))
        changed = pairing(p,i,site)
        out[site] = dict(invariants=8,independent_fits=24,tail_checks=6,
                         changed_scores=changed,repeated=7)
    print(out)
    Path("validation.json").write_text(json.dumps(out,indent=1)+"\n")


if __name__=="__main__":
    main()
