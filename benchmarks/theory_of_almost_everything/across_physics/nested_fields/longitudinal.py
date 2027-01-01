"""Small predictive code comparisons on time of day and repeated clinical status."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from scipy.special import ndtr
from physics import table, OUT

ROOT=Path(__file__).resolve().parent
SEED=777101
N=1999
HASH={"pulse":"81f3c2aa90865990ad960f6fd4e834cb2116cb9b152c3d040f2eee2a32c68cdc",
      "visits":"035875079fb7990f29880b6cffa144615e50d9eb7259752b343aa4365f5e0ecb"}


def read(name):
    path=ROOT/"inputs"/(name+".csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HASH[name]
    with path.open() as f:return list(csv.DictReader(f))


def pulse():
    rows=read("pulse")
    times=["morning","noon","one","evening"]
    a={(int(r["Day"][3:]),r["Time"]):int(r["Pulse"]) for r in rows}
    assert len(a)==len(rows)==104
    return np.array([[a[i,t] for t in times] for i in range(1,27)],float)


def pulse_bits(y):
    # Input shape (replicate, day, slot). Score integer bins, shared fitted SD
    # within each model. Today's predictions never see today's other readings.
    x=y[:,:13]
    test=y[:,13:]
    score={}
    for key,train,pred in [
        ("pooled",x,x.mean((1,2),keepdims=True)),
        ("phase",x,x.mean(1,keepdims=True)),
        ("yesterday",x[:,1:]-x[:,:-1],y[:,12:-1])]:
        resid=train if key=="yesterday" else train-pred
        sd=np.maximum(0.5,np.sqrt((resid**2).mean((1,2),keepdims=True)))
        dist=abs(test-pred)
        prob=ndtr((.5-dist)/sd)-ndtr((-.5-dist)/sd)
        assert np.all((prob>0)&(prob<=1))
        score[key]=-np.log2(prob)
    return score


def subjects():
    rows=read("visits")
    panels={}
    for r in rows:
        key=(int(r["center"]),int(r["id"]))
        panels.setdefault(key,[]).append(r)
    assert len(rows)==444 and len(panels)==111
    outputs={}
    for c in (1,2):
        y,labels=[],[]
        for key in sorted(k for k in panels if k[0]==c):
            z=sorted(panels[key],key=lambda row:int(row["visit"]))
            assert [r["visit"] for r in z]==list("1234")
            assert all(len({r[f] for r in z})==1 for f in ("baseline","treat","age","sex"))
            assert z[0]["treat"] in ("A","P")
            vals=[int(z[0]["baseline"])]+[int(r["outcome"]) for r in z]
            assert set(vals)<={0,1}
            y.append(vals)
            labels.append(int(z[0]["treat"]=="A"))
        outputs[c]=(np.array(y),np.array(labels))
    return outputs


def contexts(y):
    # Column t contains only information available before follow-up t+1.
    prior=y[:,:-1]
    n=1+np.arange(4)
    return dict(pool=prior*0,base=prior*0+prior[:,:1],prev=prior,
        base_prev=2*prior[:,:1]+prior,visit_prev=2*(n-1)+prior,
        count=5*(n-1)+prior.cumsum(1),full=(prior*2**np.arange(4)).cumsum(1)+2**n)


def forecasts(train,test,key,first,second):
    # Labels have a leading permutation dimension. Refit for each assignment.
    witharm=key.endswith("_arm")
    key=key.removesuffix("_arm")
    if key=="own":
        return ((test[:,:-1].cumsum(1)+.5)/(np.arange(4)+2))[None,:,:]
    def cells(data,arm):
        v=contexts(data)[key]
        return 2*v[None,:,:]+arm[:,:,None] if witharm else v[None,:,:]
    a,b=cells(train,first),cells(test,second)
    size=64
    assert a.max()<size and b.max()<size
    n=len(a)
    offset=size*np.arange(n)[:,None,None]
    counts=np.bincount((a+offset).ravel(),minlength=size*n)
    wins=np.bincount((a+offset).ravel(),weights=np.broadcast_to(train[:,1:],a.shape).ravel(),minlength=size*n)
    return ((wins+.5)/(counts+1))[b+offset]


def loss(y,p):
    assert np.all((p>0)&(p<1))
    return -np.log2(np.where(y[:,1:]==1,p,1-p))


def summary(task,model,length,base):
    return dict(test=task,model=model,n=length.size,bits=float(length.sum()),
                bits_per_outcome=float(length.mean()),saved_vs_pool=float(base.sum()-length.sum()))


def holm(p):
    order=np.argsort(p)
    adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def run():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    data=pulse()
    shift=rng.integers(0,4,(N,26,1))
    stack=data[np.arange(26)[None,:,None],(shift+np.arange(4))%4]
    scores=pulse_bits(np.concatenate((data[None],stack)))
    result=[summary("pulse_days_14_26",m,a[0],scores["pooled"][0]) for m,a in scores.items()]
    save={"phase":(scores["pooled"]-scores["phase"]).sum((1,2))}
    # Check lag causality, including the previous-day comparator.
    for i in range(13,26):
        alt=data.copy()
        alt[i:]+=1
        alt_scores=pulse_bits(alt[None])
        for key in scores:
            np.testing.assert_allclose(alt_scores[key][0,:i-13],scores[key][0,:i-13])
    panels=subjects()
    labels={c:np.vstack([arm,arm[rng.random((N,len(arm))).argsort(1)]]) for c,(_,arm) in panels.items()}
    for c,(y,arm) in panels.items():assert np.all(labels[c].sum(1)==arm.sum())
    checks={}
    for c in (1,2):
        train=panels[3-c][0]
        test=panels[c][0]
        a,b=labels[3-c],labels[c]
        name="clinic_"+str(c)
        models=["pool","base","prev","base_prev","visit_prev","count","full","own",
                "pool_arm","base_arm","prev_arm","count_arm","full_arm"]
        cost={}
        for key in models:
            p=forecasts(train,test,key,a[:1],b[:1])
            for visit in range(4):
                changed=test.copy()
                changed[:,visit+1:]=1-changed[:,visit+1:]
                alt=forecasts(train,changed,key,a[:1],b[:1])
                np.testing.assert_array_equal(p[:,:,:visit+1],alt[:,:,:visit+1])
            cost[key]=loss(test,p)[0]
            result.append(summary(name,key,cost[key],cost["pool"]))
        p=forecasts(train,test,"prev_arm",a,b)
        vals=loss(test,p)
        np.testing.assert_array_equal(vals[0],cost["prev_arm"])
        save[name]=(cost["prev"]-vals).sum((1,2))
        # Verify the predictions without a vectorised lookup.
        for i in range(len(test)):
            for t in range(4):
                use=(train[:,:-1]==test[i,t])&(a[0,:,None]==b[0,i])
                assert p[0,i,t]==(train[:,1:][use].sum()+.5)/(use.sum()+1)
        diff=(cost["prev"]-cost["prev_arm"]).sum(1)
        checks[name]=dict(n_people=len(diff),positive=int((diff>0).sum()),
            min_bits_saved=float(diff.min()),max_bits_saved=float(diff.max()),
            median_bits_saved=float(np.median(diff)),min_after_one_deletion=float(diff.sum()-diff.max()))
    primary=list(save)
    pvals=np.array([(1+np.count_nonzero(x[1:]>=x[0]-1e-10))/(N+1) for x in save.values()])
    adjusted=holm(pvals)
    tests=[dict(key=key,saved=float(save[key][0]),p=float(pvals[j]),holm=float(adjusted[j]),
          null_median=float(np.median(save[key][1:]))) for j,key in enumerate(primary)]
    table("prediction.tsv",result)
    table("permutations.tsv",[dict(rep=i,**{k:float(v[i]) for k,v in save.items()}) for i in range(N+1)])
    report=dict(seed=SEED,repeats=N,controls=tests,influence=checks,
                unique_center_subjects=sum(len(y) for y,v in panels.values()))
    (OUT/"test.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":run()
