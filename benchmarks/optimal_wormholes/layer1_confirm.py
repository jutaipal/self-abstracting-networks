"""Additional confirmation for a fitted incumbent, frozen before fresh seeds."""
from math import comb
from pathlib import Path
import sys
import numpy as np
from layer1_views import SIMPLE,GROUP,compose,promote
from layer1_fast import views
from check_entry import save


def confirmed(candidates,offsets,fit,end_screen,seed):
    """Pass one observed offset per development source only, in split order.
    Return the proposed correction on unlabelled sources plus audit information.
    """
    n=len(candidates["raw"])
    if not fit<end_screen<len(offsets)<n or not np.isfinite(offsets).all():
        raise ValueError("expected fit, screen, confirmation and unlabelled partitions")
    pred={"zero":np.zeros(n)}
    terms={"zero":[]}
    for k in GROUP[1:]:
        if len(candidates[k])!=n:
            raise ValueError("unaligned views")
        pred[k],terms[k]=compose(candidates[k],offsets[:fit],seed)
    cheap=promote(pred,offsets,fit,end_screen,SIMPLE)
    group=promote(pred,offsets,fit,end_screen,GROUP)
    selected=group["selected"]
    conf=slice(end_screen,len(offsets))
    gain=offsets[conf]**2-(pred[selected][conf]-offsets[conf])**2
    count=int(np.sum(gain!=0))
    wins=int(np.sum(gain>0))
    p=sum(comb(count,i) for i in range(wins,count+1))/2**count
    final=selected if p<=0.025 and gain.mean()>0 else "zero"
    labels=dict(base=group["base"],simple=cheap["selected"],group=selected,confirmed=final)
    report=dict(**labels,terms=len(terms[selected]),p_vs_zero=p,
                mean_gain=float(gain.mean()),challenger=group["proposed"],p_vs_base=group["p"])
    tail={k:pred[v][len(offsets):] for k,v in labels.items()}
    return tail["confirmed"],report,tail


FRESH=(3001,3163,3319,3461,3613,3761,3911,4057)


def run(out):
    from layer1_trial import F,S,C,N,fixture,anchor,digest
    rows=[]
    predictions=[]
    for seed in FRESH:
        x,tele,trace,blanks,event,targets,truth,standards,gain,bias,err=fixture(seed)
        groups,batch=views(x,trace,blanks,F)
        inputs=digest(tele,trace,standards)
        def evaluate(task,y,repeat):
            model_seed=seed if repeat<0 else seed+100+repeat
            correction,meta,outputs=confirmed(batch,y[:C],F,S,model_seed)
            assert np.array_equal(correction,outputs["confirmed"])
            errors={k+"_mse":float(np.mean((p-y[C:])**2)) for k,p in outputs.items()}
            rows.append(dict(seed=seed,task=task,repeat=repeat,**meta,**errors,
                             zero_mse=float(np.mean(y[C:]**2)),sha256=inputs))
            if repeat<0:
                for j in range(N-C):
                    predictions.append(dict(seed=seed,task=task,source=f"{seed}-{C+j}",event=int(event[C+j]),
                        target=y[C+j],**{k:v[j] for k,v in outputs.items()}))
        for task,signal in targets.items():
            raw=bias+gain*(truth+err+signal[:,None,None])
            y=(anchor(raw,standards)-truth).mean(axis=(1,2))
            evaluate(task,y,-1)
        rng=np.random.default_rng(119000+seed)
        y=targets["mixed"]+err.mean(axis=(1,2))
        for repeat in range(16):
            perm=np.concatenate([rng.permutation(np.arange(i,j)) for i,j in zip((0,F,S,C),(F,S,C,N))])
            evaluate("permutation",y[perm],repeat)
    save(out/"fresh.tsv",rows)
    save(out/"fresh_test.tsv",predictions)
    names=("base","simple","group","confirmed")
    for task in [*targets,"signal","permutation"]:
        rs=[r for r in rows if (r["task"]==task if task!="signal" else
                              r["task"] not in ("noise","shuffled","permutation"))]
        print(task,len(rs),"RMSE base/simple/group/confirmed",
              *(round(float(np.sqrt(np.mean([r[k+"_mse"] for r in rs]))),5) for k in names),
              "fitted group/confirmed",*(sum(r[k]!="zero" for r in rs) for k in names[-2:]),
              "with terms",*(sum(r[k]!="zero" and r["terms"]>0 for r in rs) for k in names[-2:]))
        if task=="signal":
            for left,right in (("confirmed","base"),("confirmed","simple"),("confirmed","group")):
                d=np.array([r[right+"_mse"]-r[left+"_mse"] for r in rs])
                print(left,"vs",right,"W/T/L",int((d>1e-12).sum()),int((abs(d)<=1e-12).sum()),
                      int((d< -1e-12).sum()),"seeds with lower MSE",int((d.reshape(len(FRESH),-1).mean(axis=1)>0).sum()))


if __name__=="__main__":
    run(Path(sys.argv[1]))
