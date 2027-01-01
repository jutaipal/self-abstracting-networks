"""Train two frozen H-ASA directors and compare matched specialists."""
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from san.hasa.director import SelfAbstractingDirector, MissionExperience, extract_director_features
from observations import get,SEED,DEVSET,TARGET
from language import dictionary,model,eval_model,seal,open_one,design_bytes,read_archive

E=(.03,.1,.3)
FAM=("formula","graph","hybrid")
def rms(v):
    return float(np.sqrt(np.mean(v*v)))


def write(path,rows):
    with path.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@dataclass
class Fit:
    family:str
    raw:bytes
    pred:np.ndarray


def generate(a,g,h,mask,y):
    """Pursuit on sampled rows only. Emit nested paths with quantised coefficients."""
    train=a[mask]
    assert len(y)==len(train)
    raw=model([0],[np.mean(y)])
    menu=[Fit("mean",raw,eval_model(a,raw))]
    for fam in ("generic","formula","graph","hybrid"):
        allowed=np.arange(1,g if fam=="generic" else h) if fam!="graph" else np.arange(h,a.shape[1])
        # Hybrid starts with one equation, one graph term, then either kind.
        norm=np.sqrt((train*train).sum(0))
        live=norm>1.e-10
        live[0]=False
        idx=[0]
        residual=y-y.mean()
        for k in range(min(20,len(y)-2)):
            ids=allowed
            if fam=="hybrid" and k>=1:
                ids=np.arange(h if k==1 else 1,a.shape[1])
            ids=ids[live[ids]]
            if not len(ids):
                break
            gain=np.abs(train.T@residual)[ids]/norm[ids]
            if gain.max()<=1.e-12*max(1.,np.linalg.norm(y)):
                break
            j=ids[np.argmax(gain)]
            live[j]=False
            idx.append(j)
            w=np.linalg.lstsq(train[:,idx],y,rcond=1.e-7)[0]
            residual=y-train[:,idx]@w
            if fam=="hybrid" and k==0:
                continue
            raw=model(idx,w)
            menu.append(Fit(fam,raw,eval_model(a,raw)))
    return menu


def diagnostics(a,g,h,mask,y,e):
    """Low-cost generic linear probe, occupancy and tolerance before pursuing terms."""
    u=a[mask]
    b=u[:,1:g]-u[:,1:g].mean(0)
    centered=y-y.mean()
    corr=np.abs(b.T@centered)/(np.maximum(1.e-14,np.linalg.norm(b,axis=0))*max(1.e-14,np.linalg.norm(centered)))
    z=u[:,h:]
    f=np.abs(z.T@centered)/(np.maximum(1.e-14,np.linalg.norm(z,axis=0))*max(1.e-14,np.linalg.norm(centered)))
    return extract_director_features(cur_r2=corr.max()**2,local_rbb_r2=f.max()**2,
        decoy_probe_done=False,best_decoy_gap=0.,frac_decoy_passing=0.,
        symmetry_violation=np.mean(np.sum(z!=0,axis=1))/3.,
        group_bias_ratio=min(1.,z.shape[1]/len(y)),suppression_gap=1-np.mean(np.any(z!=0,axis=0)),
        n_accepted_specialists=0,remaining_budget_frac=e,local_tried=False,rep_tried=False,
        form_tried=False,hint_signal=float(np.log2(len(y))/12))


def options(menu,fam):
    if fam=="all":
        return list(range(len(menu)))
    return [i for i,m in enumerate(menu) if m.family==fam] or [0]


def pick(menu,loss,fam,e,accuracy=False):
    ids=options(menu,fam)
    ok=[i for i in ids if loss[i]<=e]
    if ok and not accuracy:
        return min(ok,key=lambda i:(len(menu[i].raw),loss[i],menu[i].raw))
    return min(ids,key=lambda i:(loss[i],len(menu[i].raw),menu[i].raw))


def sealed(menu,y,tol):
    # Direct coding is available as a safe size fallback to every specialist.
    direct=seal(model([],[]),np.zeros_like(y),y,tol)
    blobs=[seal(m.raw,m.pred,y,tol) for m in menu]
    def cheapest(fam):
        ids=options(menu,fam)
        return min([(-1,direct)]+[(i,blobs[i]) for i in ids],
                   key=lambda p:(len(p[1]),p[0],p[1]))
    return direct,cheapest


def train(tasks,dest):
    directors=[SelfAbstractingDirector(action_space=("stop",*FAM),seed=SEED,
               max_terms_per_rule=3,stop_safety_margin=0.) for _ in range(2)]
    logs=[]
    for t in tasks:
        if t.name not in DEVSET:
            continue
        a,g,h,_=dictionary(t.name,t.x)
        for seed in range(88601,88607):
            tr,va,_=t.parts(seed)
            y=t.y[tr]
            sd=y.std()
            ps=generate(a,g,h,tr,y)
            loss=np.array([rms(m.pred[va]-t.y[va])/sd for m in ps])
            small=[Fit(m.family,m.raw,m.pred[tr]) for m in ps]
            for e in E:
                z=diagnostics(a,g,h,tr,y,e)
                direct,cheap=sealed(small,y,e*sd)
                predict={}
                save={}
                for fam in FAM:
                    i=pick(ps,loss,fam,e)
                    predict[fam]=float(loss[i]<=e)+.5/(1+loss[i]/e)-.005*np.log2(len(ps[i].raw))
                    save[fam]=1-len(cheap(fam)[1])/len(direct)
                for head,d,gains in zip(("predict","encode"),directors,(predict,save)):
                    name=f"{head}-{t.name}-{seed}-{e}"
                    d.log_experience(MissionExperience(name,z,"stop",0.,0.,counterfactual_gains=gains))
                    logs.append(dict(id=name,diagnostics=json.dumps(z.tolist()),**gains))
    write(dest/"development.tsv",logs)
    for d,head in zip(directors,("predict","encode")):
        d.fit_and_self_abstract(n_adversarial_rounds=2)
        d.freeze()
        (dest/(head+".json")).write_text(json.dumps(d.summary_dict(),indent=2,sort_keys=True)+"\n")
    return directors


def control(t,mask,mean,rng):
    # One sign per held-together group. CMS has one run per fold, so block in mass instead.
    group=t.group[mask] if t.kind!="run" else np.arange(mask.sum())//12
    sign=rng.choice([-1,1],size=group.max()+1)
    return mean+(t.y[mask]-mean)*sign[group]


def run(dest,dev_only=False):
    dest.mkdir(parents=True,exist_ok=True)
    tasks=list(get())
    assert len(tasks)==len({t.name for t in tasks})==27
    predict,encode=train(tasks,dest)
    print("directors frozen",flush=True)
    if dev_only:
        return
    preds,desc,inputs,manifest,paths=[],[],[],[],[]
    streams={k:bytearray() for k in ("hasa","all","direct")}
    for it,t in enumerate(tasks):
        x,y=t.x,t.y
        a,g,h,keys=dictionary(t.name,x)
        tr,va,te=t.parts(SEED)
        sd=float(y[tr].std())
        suite="development" if t.name in DEVSET else "pilot" if t.name in TARGET else "new"
        meta=dict(name=t.name,suite=suite,n=len(y),sd=sd)
        inputs.append((t.name,x))
        for j in range(len(y)):
            manifest.append(dict(name=t.name,i=j,group=t.group[j],part="train" if tr[j] else "val" if va[j] else "test",target=y[j]))
        # Freeze the predictive choices before any test label is scored.
        for null in (0,1):
            rng=np.random.default_rng(127601+it)
            mean=np.mean(y[tr])
            ty,vy=(control(t,mask,mean,rng) if null else y[mask] for mask in (tr,va))
            # Compare null at the same numerical tolerance as the signal.
            menu=generate(a,g,h,tr,ty)
            losses=[rms(m.pred[va]-vy)/sd for m in menu]
            if not null:
                for m,l in zip(menu,losses):
                    paths.append(dict(name=t.name,family=m.family,val=l,model=m.raw.hex()))
            frozen=[]
            for e in E:
                act,values=predict.choose_action(diagnostics(a,g,h,tr,ty,e))
                for policy in ("mean","generic",*FAM,"hasa","all","accuracy"):
                    f=act if policy=="hasa" else ("all" if policy=="accuracy" else policy)
                    j=pick(menu,losses,f,e,policy=="accuracy")
                    frozen.append((policy,e,act,j,values))
            for policy,e,act,j,values in frozen:
                m=menu[j]
                diff=m.pred[te]-y[te]
                err=rms(diff)/sd
                preds.append(dict(**meta,policy=policy,e=e,null=null,route=act,family=m.family,
                    n_val=int(va.sum()),n_test=int(te.sum()),size=len(m.raw),validation=losses[j],
                    test=err,native_rms=rms(diff),admitted=int(losses[j]<=e),
                    success=int(max(err,losses[j])<=e),within=int(np.sum(abs(diff)<=e*sd)),
                    severe=int(np.sum(abs(diff)>3*sd)),worst=max(abs(diff))/sd,
                    packet=m.raw.hex(),values=json.dumps(values,sort_keys=True)))
        # Full-data fits are separate. Both the encoder and the residuals see all targets.
        full=np.ones(len(y),dtype=bool)
        menu=generate(a,g,h,full,y)
        quality=[rms(m.pred-y)/sd for m in menu]
        for e in E:
            act,values=encode.choose_action(diagnostics(a,g,h,full,y,e*sd/y.std()))
            direct,cheap=sealed(menu,y,e*sd)
            for policy in ("direct","generic",*FAM,"hasa","all"):
                f=act if policy=="hasa" else policy
                i,packet=(-1,direct) if f in ("direct","stop") else cheap(f)
                decoded=open_one(a,packet)
                worst=max(abs(decoded-y))/sd
                assert worst<=e
                if e==.1 and policy in streams:
                    streams[policy].extend(packet)
                fam="direct" if i<0 else menu[i].family
                cost=1 if i<0 else len(menu[i].raw)
                ids=[] if f in ("direct","stop") else [j for j in options(menu,f) if quality[j]<=e]
                formula=""
                if i>=0:
                    import struct
                    formula=json.dumps([(keys[k],v) for k,v in struct.iter_unpack("<Hf",menu[i].raw[1:])])
                desc.append(dict(**meta,policy=policy,e=e,route=act,family=fam,bytes=len(packet),
                    model_bytes=cost,residual_bytes=len(packet)-12-cost,limit=e*sd,
                    max_error=worst,decoded_rms=rms(decoded-y)/sd,
                    base_rms=quality[i] if i>=0 else rms(y)/sd,
                    model_only_min_bytes=min((len(menu[j].raw) for j in ids),default=""),
                    formula=formula,packet=packet.hex(),values=json.dumps(values,sort_keys=True)))
        print(t.name,flush=True)
    write(dest/"predictions.tsv",preds)
    write(dest/"compression.tsv",desc)
    write(dest/"splits.tsv",manifest)
    write(dest/"paths.tsv",paths)
    design=design_bytes(inputs)
    (dest/"design.bin").write_bytes(design)
    for key,stream in streams.items():
        (dest/(key+".bin")).write_bytes(stream)
        out=list(read_archive(design,stream))
        assert len(out)==len(tasks)
        for t,(name,rec) in zip(tasks,out):
            assert t.name==name and max(abs(t.y-rec))<=.1*t.y[t.parts(SEED)[0]].std()
        print(key,len(stream),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),"--development" in sys.argv)
