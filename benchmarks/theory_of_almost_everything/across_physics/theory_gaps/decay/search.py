"""H-ASA actor/critic and gate with fixed time-series specialist families."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from san.hasa.director import SelfAbstractingDirector, MissionExperience
from san.hasa.gates import Tier0Gatekeeper
from san.hasa.types import MissionSpec, PillarProposal
from panels import TASKS, blocks, subset

ACTIONS = ("local","aux","state","both","mixed")
GROUPS = dict(history=("hist",),clock=("hist","clock"),
              local=("hist","clock","local"),aux=("hist","clock","aux"),
              state=("hist","clock","state"),both=("hist","clock","aux","state"),
              mixed=("hist","clock","local","aux","state","mix"))
BASE = ("mean","simple","history","clock")


def loss(y,p):
    return float(np.mean((y-p)**2))


def predict(train,app,ablations=False):
    # Fit using the development segment only. No tuning on confirmation or test.
    y = train["y"]
    mu = y.mean()
    pred = [{"mean":np.full(len(x["y"]),mu),"simple":x["simple"]} for x in app]
    columns = {name:np.column_stack([train[k] for k in keys]) for name,keys in GROUPS.items()}
    for name,x in columns.items():
        XX = [np.column_stack([xx[k] for k in GROUPS[name]]) for xx in app]
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale<1.e-8] = 1.
        def standardize(a):
            return np.clip((a-center)/scale,-8,8)
        a = standardize(x)
        keep = {name:np.ones(a.shape[1],bool)}
        if ablations and name=="both":
            skip = train["hist"].shape[1]+train["clock"].shape[1]
            for k,f in enumerate(("temperature","humidity","pressure","tvoc")):
                mask = np.ones(a.shape[1],bool)
                mask[skip+k:skip+16:4] = False
                keep["without_"+f] = mask
        for label,mask in keep.items():
            z = a[:,mask]
            alpha = max(10.,.001*len(y))
            beta = np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-mu))
            for values,u in zip(pred,XX):
                values[label] = mu+standardize(u)[:,mask]@beta
    return pred


def diagnostics(y, values):
    base = min(BASE,key=lambda k:loss(y,values[k]))
    score = loss(y,values[base])
    # Five custom director features after its 16 reserved fields. No task ID.
    x = np.array([1-loss(y,values[k])/max(score,1.e-12) for k in ACTIONS])
    return base,np.r_[np.zeros(16),np.clip(x,-.25,1)]


def policy():
    director=SelfAbstractingDirector(action_space=("stop",)+ACTIONS,seed=45001,
                                    stop_safety_margin=.001,max_terms_per_rule=3)
    def log(train,sc,cf,name):
        ps,pc = predict(train,[sc,cf])
        base,features = diagnostics(sc["y"],ps)
        cur = loss(cf["y"],pc[base])
        utility = {k:float(np.clip(1-loss(cf["y"],pc[k])/max(cur,1.e-12),-.25,1)) for k in ACTIONS}
        director.log_experience(MissionExperience(name,features,"stop",0.,0.,counterfactual_gains=utility))
    # Episodes are all internal to the earliest 40%. Keep a gap between fit,
    # screen and reward to avoid sharing a horizon in this policy fit.
    for name in TASKS:
        train = blocks(name)[0]
        for j,ix in enumerate(np.array_split(np.arange(len(train["y"])),6)):
            n = len(ix)
            log(*[subset(train,t) for t in
                (ix[:n//2-6],ix[n//2:3*n//4-6],ix[3*n//4:])],f"{name}-{j}")
    for j in range(90):
        sim = synthetic(46000+j,j%6,960)
        log(*[subset(sim,t) for t in np.split(np.arange(960),[480,720])],f"sim-{j}")
    director.fit_and_self_abstract(n_adversarial_rounds=2)
    director.freeze()
    return director


def synthetic(seed,kind,n):
    rng = np.random.default_rng(seed)
    x = {k:rng.normal(size=(n,d)) for k,d in
         (("hist",6),("clock",4),("aux",4),("state",2))}
    a,b = x["aux"][:,0],x["state"][:,0]
    x["local"] = x["hist"][:,:2]**2
    x["mix"] = (a*b)[:,None]
    signals = [np.zeros(n),x["local"][:,0],a,b,a+b,a*b]
    x["y"] = rng.normal(size=n)+.55*signals[kind]
    x["simple"] = np.zeros(n)
    return x


def run(director,parts,room=False,*,gate_type=Tier0Gatekeeper):
    train,sc,cf,ts = parts
    ps,pc,pt = predict(train,[sc,cf,ts],room)
    baseline,x = diagnostics(sc["y"],ps)
    act,values = director.choose_action(x)
    # Both the director's recommendation and a prespecified screen challenger
    # go through Tier 0. If neither clears it, retain the baseline.
    challenger = min(ACTIONS,key=lambda k:loss(sc["y"],ps[k]))
    order = list(dict.fromkeys([k for k in (act,challenger) if k!="stop"]))
    refscale = max(1.e-9,train["y"].std())
    gate = gate_type(MissionSpec("radiation","predict a future observation",primary_metric="mse"),
                    (cf["y"]-pc[baseline])/refscale,y_screen=(sc["y"]-ps[baseline])/refscale)
    verdict = []
    for num,k in enumerate(order):
        proposal = PillarProposal(k,"2C_symmetry_loss",(ps[k]-ps[baseline])/refscale,
                                (pc[k]-pc[baseline])/refscale,
                                struct_bits=4.,n_candidates_searched=len(GROUPS)+2,
                                provenance={"uses_eki":False,"type":"forecast specialist"})
        decision = gate.evaluate_and_gate(proposal,cycle_idx=num)
        verdict.append(dict(name=k,accepted=decision.accepted,bits=decision.net_mdl_gain_bits,
                            reasons=decision.rejection_reasons))
        if gate_type is not Tier0Gatekeeper:
            verdict[-1]["evidence"]=decision.overfit_report.get("forecast_evidence")
    selected = gate.champion_proposal.name if gate.champion_proposal is not None else baseline
    return dict(rows=[len(s["y"]) for s in parts],baseline=baseline,director=act,
                values=values,challenger=challenger,gate=verdict,choice=selected,
                costs={k:[loss(t["y"],p[k])**.5 for t,p in ((sc,ps),(cf,pc))] for k in ps}),pt


def main():
    director = policy()
    Path("director.json").write_text(json.dumps(director.summary_dict(),indent=1,allow_nan=False)+"\n")
    results = {}
    for name in TASKS:
        data = blocks(name)
        results[name],_ = run(director,data,name.startswith("room"))
        r=results[name]
        print(name,r["baseline"],r["director"],r["challenger"],r["gate"],r["choice"])
    controls=[]
    for j,kind in product(range(8),(0,2,5)):
        data=synthetic(62000+10*j+kind,kind,5000)
        tt=[subset(data,i) for i in np.split(np.arange(5000),[2000,2750,3500])]
        rec,pr = run(director,tt)
        rec.update(kind=kind,seed=62000+10*j+kind,
                   gain=1-loss(tt[-1]["y"],pr[rec["choice"]])/loss(tt[-1]["y"],pr[rec["baseline"]]))
        controls.append(rec)
    for kind in (0,2,5):
        print("control",kind,[round(r["gain"],3) for r in controls if r["kind"]==kind])
    Path("controls.json").write_text(json.dumps(controls,indent=1,allow_nan=False)+"\n")
    Path("choices.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
