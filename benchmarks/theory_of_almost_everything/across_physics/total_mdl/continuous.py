"""Integrate continuous calibration coefficients exactly, conditional on the laws."""
import csv
import json
from pathlib import Path
import numpy as np
from lab import responses

OUT=Path("results")
LOG=np.log(2)
SEED=1042027
N=100000


def partitions(n):
    # Restricted growth words are canonical, no permutation of identical blocks.
    if n==1:
        yield (0,)
        return
    for x in partitions(n-1):
        for z in range(max(x)+2):
            yield x+(z,)


def integrated(x,s,p,tau):
    # Relative to the fixed response. The fit gain is evaluated at the posterior
    # mean with a quadratic prior charge. Occam is the precision-volume charge.
    occam=0.
    gain=0.
    means=[]
    for v in sorted(set(p)):
        take=p==v
        w=1/s[take]**2
        prec=tau**-2+w.sum()
        b=x[...,take]@w
        occam+=np.log1p(tau**2*w.sum())/(2*LOG)
        gain+=b*b/(2*prec*LOG)
        means.append(b/prec)
    return occam,gain,means


def sequential(x,s,p,tau):
    total=0.
    for i in range(len(x)):
        j=np.flatnonzero(p[:i]==p[i])
        prec=tau**-2+(1/s[j]**2).sum()
        mean=(x[j]/s[j]**2).sum()/prec
        var=s[i]**2+1/prec
        total+=np.log(var/s[i]**2)+(x[i]-mean)**2/var-(x[i]/s[i])**2
    return total/(2*LOG)


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    names,y,s=responses()
    x=y-1.
    plans=np.array(list(partitions(5)))
    mult=np.bincount(plans.max(1)+1)
    assert mult.tolist()==[0,1,15,25,10,1]
    rows=[]
    for scale in (.5,1.,2.):
        for tau in (.0001,.001,.01,.1,1.):
            # ideal lengths for equal weights on k=0..5, uniform within k
            for p in plans:
                k=int(max(p)+1)
                a,g,m=integrated(x,s*scale,p,tau)
                direct=sequential(x,s*scale,p,tau)
                np.testing.assert_allclose(a-g,direct,atol=1e-9,rtol=1e-9)
                # Independent check via 5 by 5 covariance determinant and solve.
                S=np.diag((scale*s)**2)
                V=S+tau**2*(p[:,None]==p)
                full=(np.linalg.slogdet(V)[1]-np.linalg.slogdet(S)[1]+
                      x@(np.linalg.solve(V,x)-np.linalg.solve(S,x)))/(2*LOG)
                np.testing.assert_allclose(a-g,full,atol=1e-7)
                penalty=float(np.log2(mult[k]))
                rows.append(dict(noise=scale,tau=tau,k=k,group="".join(map(str,p)),
                    block_bits=penalty,precision_bits=a,fit_gain=g,
                    net_if_given=a-g,net_bits=a-g+penalty,means=json.dumps(m)))
    write(OUT/"partitions.tsv",rows)
    summary=[]
    for t in sorted({(q["noise"],q["tau"]) for q in rows}):
        u=[q for q in rows if (q["noise"],q["tau"])==t]
        known=next(q for q in u if q["group"]=="01111")
        z=dict(noise=t[0],tau=t[1],fixed=0.,given_probe_split=known["net_if_given"])
        for k in range(1,6):
            a=[q for q in u if q["k"]==k]
            winner=min(a,key=lambda q:q["net_bits"])
            z[f"best{k}"]=winner["net_bits"]
            z[f"group{k}"]=winner["group"]
            z[f"mix{k}"]=-np.log2(np.mean([2**(-q["net_if_given"]) for q in a]))
        summary.append(z)
    write(OUT/"sensitivity.tsv",summary)
    scores=[]
    normal=np.random.default_rng(SEED).normal(size=(N,5))
    for shift in (0.,.02):
        xx=normal*s
        xx[:,0]+=shift
        best=np.zeros((N,6))
        best[:,1:]=np.inf
        for p in plans:
            k=max(p)+1
            a,g,_=integrated(xx,s,p,.01)
            best[:,k]=np.minimum(best[:,k],a-g+np.log2(mult[k]))
        wins=np.argmin(best,axis=1)
        scores.append(dict(seed=SEED,n=N,neutron_shift=shift,
             winning_counts=np.bincount(wins,minlength=6).tolist()))
    (OUT/"null.json").write_text(json.dumps(scores,indent=2)+"\n")
    print(next(q for q in summary if q["tau"]==.01 and q["noise"]==1))
    print(scores)


if __name__=="__main__":
    run()
