"""Controlled disagreement, confounding and experiment selection. Synthetic only."""
from dataclasses import replace
import json
import numpy as np
from san.hasa.frame_consolidator import (
    SelfAbstractingFrameConsolidator, ProofRoute, MechanismPortfolio)
from san.hasa.finitist_graph_mdl import FiniteAmbiguityResolver
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from san.visionary.semantic_composer import SemanticComposer, StructuralConcept
from generate import save, OUT


def state(phi, rng):
    # Random local phases give the same pure-state tangle. Flip columns
    # for the second half of ideal evolution to refocus the nonlocal phase.
    local = rng.uniform(-3,3,(len(phi),2,1)) + rng.uniform(-3,3,(len(phi),1,2))
    branch = local.copy()
    branch[:,1,1] += phi
    echo = (branch+branch[:,:,::-1])/2
    vals = []
    for phases in (local,branch,echo):
        a = np.exp(1j*phases)/2
        rho = a @ a.conj().transpose(0,2,1)
        vals.append(4*np.linalg.det(rho).real)
    assert np.max(np.abs(vals[0]))<1e-14
    assert np.max(np.abs(vals[1]-np.sin(phi/2)**2))<1e-14
    assert np.max(np.abs(vals[2]))<1e-14
    return vals


def fits():
    records, raw, null = [], [], []
    for seed in [74201,74202,74203]:
        rng = np.random.default_rng(seed)
        p = np.r_[rng.uniform(0,2*np.pi,191),np.pi]
        local, coherent, echo = state(p,rng)
        v = np.repeat(np.sin(p/2)**2,2)
        phase = np.repeat(p,2)
        gate = np.tile([0.,1.],len(p))
        y = np.column_stack((echo,coherent)).ravel()
        assert np.max(abs(y-gate*v))<1e-14
        # Round the exact mathematical zeros to avoid accidental source leakage.
        y = np.where(gate==0,0.,y)
        groups = np.repeat(np.arange(len(p)),2)
        fit, test = groups<128, groups>=128
        assert set(phase[fit]).isdisjoint(phase[test])
        for i,t in enumerate(p):
            raw.append(dict(seed=seed, kind="train" if i<128 else "test", phi=t,
                            product=local[i], coherent=coherent[i], echo=echo[i]))
        def report(case, api, predicted, expression):
            assert predicted.shape == y[test].shape and np.isfinite(predicted).all()
            err = abs(predicted-y[test])
            records.append(dict(seed=seed, case=case, api=api, worst=max(err),
                                rmse=np.mean(err**2)**.5, misses=sum(err>1e-10),
                                at_pi_low=predicted[-2], at_pi_high=predicted[-1],
                                expression=expression))
        report("hidden","minimax",v[test]/2,"v/2")
        report("intervention","given",gate[test]*v[test],"b*v")
        report("tag_reversal","given",(1-gate[test])*v[test],"(1-b)*v")
        for case, X in [
            ("hidden_raw",phase[:,None]), ("hidden",v[:,None]),
            ("observed_raw",np.c_[phase,gate]), ("observed",np.c_[v,gate])]:
            h = UniversalMathGraphProjector().fit_empirical(X[fit],y[fit])
            sc = SemanticComposer().compose_numeric(X[fit], y[fit], groups=groups[fit],seed=seed)
            for api,fn,expr in [("H-ASA",h.graph.eval_batch,h.math_expression),
                      ("SC",lambda x:sc.predict(x).mean," | ".join(sc.explain_terms()))]:
                yp = fn(X[test])
                report(case,api,yp,expr)
                if case.startswith("hidden"):
                    assert np.allclose(yp[::2],yp[1::2],atol=1e-13,rtol=0)
                    assert np.max(abs(yp-y[test])) >= .5-1e-13
                else:
                    flipped = X[test].copy()
                    flipped[:,1] = 1-flipped[:,1]
                    report(case+"_reversed",api,fn(flipped),expr)
        # Flip the labels within each pair. Select the best of both directions
        # on train. Test the chosen direction against independent pair flips.
        flips = rng.integers(0,2,size=(999,len(p)))
        costs = flips[:,:128] @ (v[:256:2]**2)
        flip_rule = costs > (v[:256:2]**2).sum()/2
        errors = ((flips[:,128:]!=flip_rule[:,None])*v[256::2]).max(axis=1)
        for i,w in enumerate(errors):
            null.append(dict(seed=seed, draw=i, reversed=int(flip_rule[i]), max_error=w))
    save("conflict.tsv",records)
    save("phase_pairs.tsv",raw)
    save("gate_null.tsv.gz",null)
    return records


def symbolic():
    # Cost units supplied only to exercise API ordering. Both local routes
    # pass their own checks. An alternative has to pass both labelled arms.
    store = {}
    for setting in ("formula_only","declared","bad_midpoint","control_supplied"):
        alt = []
        if setting=="control_supplied":
            alt = [ProofRoute("conditioned","control",{},16,0.,True,"b*v")]
        elif setting=="bad_midpoint":
            alt = [ProofRoute("average","compromise",{},16,.5,False,"v/2")]
        portfolios = []
        for i,expr in enumerate(("0","sin(phi/2)^2")):
            assumptions = {} if setting=="formula_only" else {"nonlocal_phase":bool(i)}
            default = ProofRoute("arm"+str(i),"local",assumptions,8,0.,True,expr)
            portfolios.append(MechanismPortfolio("case"+str(i),[default]+alt,default.route_id))
        result = SelfAbstractingFrameConsolidator().consolidate(portfolios,er_max=1e-10)
        store[setting] = result.to_dict()
    # Matched metadata, opposite numerical assertions. Manipulate metadata
    # alone to reveal what triggers the structural conflict detector.
    a = StructuralConcept("product","science","continuous","slow_macro","linear_arc",
                          .3,.2,.1,macro_invariants=("tangle at pi = 0",))
    b = replace(a,name="joint",macro_invariants=("tangle at pi = 1",))
    for key,other in [("opposite",b),("equal",replace(b,macro_invariants=a.macro_invariants)),
                      ("metadata",replace(b,granularity="discrete_atomic"))]:
        obj = SemanticComposer().compose(base=a,inject=[other],target_medium="science")
        store["SC_"+key] = dict(conflicts=[cf.axis for cf in obj.conflicts],
                                warning=obj.redundant_warning, guarantee=obj.has_formal_guarantee)
    # Finite model index. Echo and phi=2*pi give the same result in both.
    # Returned observations are ideal thresholded answers from a simulator.
    resolver = FiniteAmbiguityResolver(lambda h:0, [(0,),(1,)])
    for scenario in ("echo_only","phase_scan"):
        probes = {"echo":lambda h:0, "full_period":lambda h:0}
        if scenario=="phase_scan":
            probes["pi_without_echo"] = lambda h:int(h[0]*np.sin(np.pi/2)**2>.5)
        for h in [(0,),(1,)]:
            tr = resolver.resolve_with_discriminating_probes(h,probes,max_probes=1)
            store[scenario+str(h[0])] = tr.to_dict()
    (OUT/"conflict_api.json").write_text(json.dumps(store,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    fits()
    symbolic()
