"""Frozen H-ASA routing, finite packet search and independent scoring."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from san.hasa.director import SelfAbstractingDirector, MissionExperience, extract_director_features
from measurements import DEV,TARGET,split,data
from codec_physics import catalogue,decode,pick,rms,ERRORS

FAMILIES=("formula","graph","hybrid")
SEED=90311


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diagnostic(v,a,y,scale,e):
    """Inputs to the routing decision are available before specialist fitting."""
    approx=a@(scale/v[:,0]**2)
    r=y-approx
    degree=np.sum(np.abs(a),0)
    occupied=degree>0
    exposure=np.mean(occupied)
    ratio=float(np.sum(np.abs(a.T@r))/(2*np.sum(np.abs(r))+1.e-12))
    return extract_director_features(
        cur_r2=1-float(np.mean(r*r)/(np.var(y)+1.e-12)),
        local_rbb_r2=float(np.mean(np.abs(r)<e)),decoy_probe_done=False,
        best_decoy_gap=0.,frac_decoy_passing=0.,symmetry_violation=0.,
        group_bias_ratio=ratio,suppression_gap=1-exposure,n_accepted_specialists=0,
        remaining_budget_frac=float((np.log10(e)+1)/5),local_tried=False,
        rep_tried=False,form_tried=False)


def errors(programs,idx,obs):
    return np.array([rms(p.pred[idx]-obs) for p in programs])


def train_director():
    d=SelfAbstractingDirector(action_space=("stop",*FAMILIES),seed=SEED,
                              max_terms_per_rule=3,stop_safety_margin=0.)
    records=[]
    for s in DEV:
        v,a,y,group,refs,scale,*_=data(s)
        for j in range(6):
            tr,val,hold=split(group,88100+j)
            ps=catalogue(v,a,y[tr],tr,scale)
            scores=errors(ps,val,y[val])
            for e in ERRORS:
                before=diagnostic(v,a[tr],y[tr],scale,e)
                reward={}
                for f in FAMILIES:
                    i,ok=pick(ps,scores,e,f)
                    # A successful small packet beats a failed or long one.
                    # The reward uses held-out data of development species only.
                    reward[f]=float((1. if ok else 0.)+.4/(1+scores[i]/e)-.04*np.log2(ps[i].bits/8))
                key=f"{s}-{j}-{e}"
                d.log_experience(MissionExperience(key,before,"stop",0.,0.,counterfactual_gains=reward))
                records.append(dict(task=key,**reward,diagnostics=json.dumps(before.tolist())))
    d.fit_and_self_abstract(n_adversarial_rounds=2)
    d.freeze()
    return d,records


def source_split(groups,ref,seed):
    # Prefer an entire source close to 20%. Quarantine any sibling multiplets.
    choices=[]
    for b in np.unique(ref):
        hold=ref==b
        keep=~np.isin(groups,groups[hold])
        if hold.sum()<5 or keep.sum()<20 or len(np.unique(groups[keep]))<5:
            continue
        choices.append((abs(hold.mean()-.2),b))
    if not choices:
        return
    hold=ref==min(choices)[1]
    keep=~np.isin(groups,groups[hold])
    u=np.random.default_rng(seed).permutation(np.unique(groups[keep]))
    val=np.isin(groups,u[:max(1,len(u)//4)])
    tr=keep&~val
    assert not np.intersect1d(ref[tr|val],ref[hold]).size
    return tr,val,hold


def break_association(y,g,mask,seed):
    """Preserve each multiplet as a block. Inputs are canonically sorted by ID."""
    rng=np.random.default_rng(seed)
    sub=g[mask]
    out=y.copy()
    moved=0
    u,count=np.unique(sub,return_counts=True)
    for k in np.unique(count):
        b=u[count==k]
        if len(b)<2:
            continue
        ids=np.stack([np.flatnonzero(sub==i) for i in rng.permutation(b)])
        out[ids]=y[np.roll(ids,1,axis=0)]
        moved+=ids.size
    return out,moved


def decide(d,v,a,scale,tr,val,train_y,val_y):
    # Compute the routes first. Full enumeration is the costlier audit comparator.
    routes={}
    for e in ERRORS:
        z=diagnostic(v,a[tr],train_y,scale,e)
        action,values=d.choose_action(z)
        routes[e]=(action,values)
    ps=catalogue(v,a,train_y,tr,scale)
    losses=errors(ps,val,val_y)
    frozen=[]
    for e in ERRORS:
        action,values=routes[e]
        for policy in ("mean",*FAMILIES,"hasa","all"):
            family=policy
            if policy=="hasa":
                family=action if action!="stop" else "mean"
            if policy=="all":
                family=None
            i,ok=pick(ps,losses,e,family)
            item=ps[i]
            frozen.append(dict(e=e,policy=policy,route=action,family=item.family,
                               val_ok=int(ok),val_rmse=losses[i],bits=item.bits,
                               mode=item.mode,precision=item.precision,corrections=item.count,
                               program=item.raw.hex(),values=json.dumps(values,sort_keys=True)))
    return frozen,ps,losses


def projected(a,y):
    w=np.linalg.lstsq(a,y,rcond=None)[0]
    residual=y-a@w
    np.testing.assert_allclose(a.T@residual,0.,rtol=0.,atol=1.e-5)
    return residual


def full_code(s,v,a,y,scale):
    # Descriptive full-data fit only. Called after all predictive episodes.
    r=projected(a,y)
    floor=rms(r)
    rank=np.linalg.matrix_rank(a)
    full=np.ones(len(y),bool)
    programs=catalogue(v,a,y,full,scale)
    loss=errors(programs,full,y)
    literal=y.astype(">f4").tobytes()
    raw_rmse=rms(np.frombuffer(literal,dtype=">f4").astype(float)-y)
    assert min(sc for sc,p in zip(loss,programs) if p.family!="mean")+1e-6>=floor
    out=[]
    for e in ERRORS:
        for family in (*FAMILIES,"all"):
            i,ok=pick(programs,loss,e,None if family=="all" else family)
            p=programs[i]
            out.append(dict(species=s,e=e,policy=family,edges=len(y),vertices=len(v),
                            cycles=len(y)-rank,floor=floor,literal_bits=8+len(literal)*8,
                            literal_rmse=raw_rmse,feasible=int(ok),family=p.family,
                            bits=p.bits,rmse=loss[i],mode=p.mode,corrections=p.count,
                            precision=p.precision,program=p.raw.hex()))
    return out,r


def run(path,development=False):
    path.mkdir(parents=True,exist_ok=True)
    d,experiences=train_director()
    write(path/"development.tsv",experiences)
    (path/"director.json").write_text(json.dumps(d.summary_dict(),indent=1,sort_keys=True)+"\n")
    print("frozen",len(experiences),d.total_description_bits(),flush=True)
    if development:
        return
    trials,assign,packets=[],[],[]
    for s in TARGET:
        v,a,y,g,r,scale,edges,refs=data(s)
        for regime in ("primary","null","source"):
            parts=source_split(g,r,SEED) if regime=="source" else split(g,SEED)
            if parts is None:
                print("ineligible",regime,s,flush=True)
                continue
            tr,val,test=parts
            assert not (np.any(tr&val) or np.any((tr|val)&test))
            assert not np.intersect1d(g[test],g[tr|val]).size
            assert not np.intersect1d(g[val],g[tr]).size
            ty,vy=y[tr],y[val]
            moved=0
            if regime=="null":
                ty,n=break_association(ty,g,tr,SEED+7)
                vy,k=break_association(vy,g,val,SEED+23)
                moved=n+k
            frozen,ps,losses=decide(d,v,a,scale,tr,val,ty,vy)
            # Preserve the finite menu and validation risks. No test-wide selection.
            for candidate,loss in zip(ps,losses):
                packets.append(dict(species=s,regime=regime,family=candidate.family,
                                    bits=candidate.bits,validation=loss,program=candidate.raw.hex()))
            both=np.all((a==0)|np.any(a[tr]!=0,axis=0),axis=1)
            for row in frozen:
                pred=decode(bytes.fromhex(row["program"]),v,a,scale)
                rmse=rms(pred[test]-y[test])
                def subset(mask):
                    subset=test&mask
                    return rms(pred[subset]-y[subset]) if subset.any() else ""
                trials.append(dict(species=s,regime=regime,n_train=int(tr.sum()),n_val=int(val.sum()),
                    n_test=int(test.sum()),moved=int(moved),known=int((test&both).sum()),
                    test_rmse=rmse,test_mae=np.mean(np.abs(pred[test]-y[test])),
                    known_rmse=subset(both),novel_rmse=subset(~both),
                    test_ok=int(rmse<=row["e"]),success=int(row["val_ok"] and rmse<=row["e"]),**row))
            for i,edge in enumerate(edges):
                partition="train" if tr[i] else "validation" if val[i] else "test" if test[i] else "quarantine"
                assign.append(dict(species=s,regime=regime,index=i,lower=str(edge[0]),upper=str(edge[1]),
                              references=",".join(sorted(refs[edge])),group=g[i],partition=partition,
                              known=int(both[i]),obs_cm_inv=y[i]))
            print(s,regime,len(ps),flush=True)
    write(path/"predictive.tsv",trials)
    write(path/"assign.tsv",assign)
    write(path/"packets.tsv",packets)
    done=[]
    cycles=[]
    for s in DEV+TARGET:
        v,a,y,g,r,scale,edges,refs=data(s)
        rows,residual=full_code(s,v,a,y,scale)
        done.extend(rows)
        for i,err in enumerate(residual):
            cycles.append(dict(species=s,index=i,lower=str(edges[i][0]),upper=str(edges[i][1]),
                               obs_cm_inv=y[i],cycle_residual=err))
    write(path/"descriptive.tsv",done)
    write(path/"cycles.tsv",cycles)


if __name__=="__main__":
    run(Path(sys.argv[1]),"--development" in sys.argv)
