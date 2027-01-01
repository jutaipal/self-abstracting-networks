"""Exploratory follow-up after observing two different H-ASA endpoint fits."""
import csv
import json
import numpy as np
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from san.hasa.finitist_graph_mdl import FiniteAmbiguityResolver
from san.visionary.semantic_composer import SemanticComposer
from generate import save, OUT


def from_state(x,b):
    # Fraction (1-b)/2 spent with path labels exchanged on one system.
    f = (1-b)/2
    A = np.zeros((len(x),2,2))
    A[:,1,1] = x
    psi = np.exp(1j*((1-f[:,None,None])*A+f[:,None,None]*A[:,:,::-1]))/2
    tangle = 4*abs(np.linalg.det(psi))**2
    assert max(abs(tangle-np.sin(x*b/2)**2))<2e-14
    return tangle


def solve():
    answers, raw = [], []
    with (OUT/"phase_pairs.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    for seed in (74201,74202,74203):
        rng = np.random.default_rng(seed+1000)
        dev = [r for r in rows if r["kind"]=="train" and int(r["seed"])==seed]
        x = np.repeat([float(r["phi"]) for r in dev],2)
        gate = np.tile([0.,1.],len(dev))
        y = np.column_stack((np.zeros(len(dev)),[float(r["coherent"]) for r in dev])).ravel()
        z = rng.uniform(0,2*np.pi,256)
        assert not set(x).intersection(z)
        # Same row budget across conditions, more unique phases without pairing.
        unpaired = rng.permutation(gate)
        t = np.r_[rng.uniform(.01,2*np.pi-.01,96),2*np.pi]
        if set(t).intersection(np.r_[x,z]):
            raise ValueError("phase overlap")
        designs = {"endpoints":(np.repeat(t,2),np.tile([0.,1.],len(t))),
                   "interior":(t,np.r_[rng.uniform(.05,.95,96),.5])}
        for arm,u,b,target in [
            ("paired_phase",x,gate,y),
            ("paired_response",x,gate,y),
            ("single_law",z,np.ones_like(z),from_state(z,np.ones_like(z))),
            ("unpaired",z,unpaired,from_state(z,unpaired))]:
            def features(u,b):
                if arm=="single_law":
                    return u[:,None]
                return np.column_stack((np.sin(u/2)**2 if arm=="paired_response" else u,b))
            X = features(u,b)
            h = UniversalMathGraphProjector().fit_empirical(X,target)
            groups = np.repeat(np.arange(128),2) if arm.startswith("paired") else np.arange(len(u))
            sc = SemanticComposer().compose_numeric(X,target,groups=groups,seed=seed)
            for test,(angle,control) in designs.items():
                real = from_state(angle,control)
                T = features(angle,control)
                for api,pred in [("H-ASA",h.graph.eval_batch(T)),("SC",sc.predict(T).mean)]:
                    assert np.isfinite(pred).all()
                    answers.append(dict(seed=seed, arm=arm, test=test, api=api,
                                       n=len(real), worst=max(abs(pred-real)),
                                       rmse=np.mean((pred-real)**2)**.5,
                                       probe=pred[-1] if test=="interior" else "",
                                       formula=h.math_expression if api=="H-ASA" else " | ".join(sc.explain_terms())))
                    for i,val in enumerate(pred):
                        raw.append(dict(seed=seed, arm=arm, test=test, api=api, i=i,
                                        phi=angle[i], b=control[i], actual=real[i], predicted=val))
    save("intervention.tsv",answers)
    save("intervention_raw.tsv.gz",raw)
    # The two fitted hypotheses agree for b in {0,1}. Test a three-point
    # menu with deterministic thresholded outcomes, avoiding float ties.
    def observation(x,b):
        def observe(h):
            v = np.sin(b*x/2)**2 if h[0]==0 else b*np.sin(x/2)**2
            return int(v>.5)
        return observe
    probe = FiniteAmbiguityResolver(observation(np.pi,1),[(0,),(1,)])
    choices = {"echo":observation(np.pi,0), "full":observation(2*np.pi,1),
               "partial":observation(2*np.pi,.5)}
    trace = [probe.resolve_with_discriminating_probes((i,),choices,max_probes=1).to_dict() for i in (0,1)]
    assert all(t["probes_used"]==["partial"] and t["resolved_uniquely"] for t in trace)
    (OUT/"probe.json").write_text(json.dumps(trace,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    solve()
