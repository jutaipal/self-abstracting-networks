"""Conditional law syntax, continuous information and a hard measurement tolerance."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from continuous import partitions, write
from lab import responses, lower

OUT = Path("theory")
# Compact conventional field notation in a fixed interpreter. This is a labelled
# action, not a program that solves a quantum field theory. See README for units.
HEADER = "4D(-+++);integrate(sqrt(-g),d4x);minimal(g,spin);"
MATTER = ("quantum[SU3:gs,SU2:gw,U1:gy;3*(QL(3,2,1),uR(3,1,4),dR(3,1,-2),"
          "LL(1,2,-3),eR(1,1,-6));H(1,2,3);"
          "-(Glu^2+W^2+B^2)/4+theta*gs^2*Glu*dual(Glu)/(32*pi^2)"
          "+sum(bar(f)*i*slashD(f))-|D(H)|^2+mu2*|H|^2-lambda*|H|^4"
          "-(bar(QL)*diag(yu,yc,yt)*tilde(H)*uR"
          "+bar(QL)*CKM(a12,a13,a23,delta)*diag(yd,ys,yb)*H*dR"
          "+bar(LL)*diag(ye,ymu,ytau)*H*eR+h.c.)]")
GRAVITY = "classical[(RicciScalar-2*Lambda)/(16*pi*G)]"
SM = "gs gw gy theta mu2 lambda yu yc yt a12 a13 a23 delta yd ys yb ye ymu ytau".split()
GR = ["G", "Lambda"]


def packet(split):
    # Both junctions mean addition in the same action. Only the partition differs.
    body = (HEADER + MATTER + ("|" if split else "+") + GRAVITY).encode("ascii")
    return len(body).to_bytes(4,"big")+body


def read_packet(buf):
    assert int.from_bytes(buf[:4],"big") == len(buf)-4
    txt = buf[4:].decode("ascii")
    assert txt.startswith(HEADER) and txt.endswith(GRAVITY)
    junction = len(txt)-len(GRAVITY)-1
    assert txt[junction] in "+|"
    return txt[len(HEADER):junction], txt[junction+1:]


def information(B, noise):
    # B is prior-scaled and whitened by the baseline noise covariance.
    s = np.linalg.svd(B, compute_uv=False)
    return float(np.log2(1+(s/noise)**2).sum()/2)


def action():
    assert len(SM)==19 and len(set(SM+GR))==21
    assert read_packet(packet(0))==read_packet(packet(1))==(MATTER,GRAVITY)
    for mode in (0,1):
        (OUT/("split.bin" if mode else "joined.bin")).write_bytes(packet(mode))
    checks = []
    # Check invariance with arbitrary correlated prior and correlated noise.
    rng=np.random.default_rng(11012027)
    J,T,S,Q = (rng.normal(size=(n,m)) for n,m in ((9,21),(21,21),(9,9),(21,21)))
    T=T@T.T+np.eye(21)
    S=S@S.T+np.eye(9)
    Q=np.linalg.qr(Q)[0]
    for noise in (1,.1,.01):
        B=np.linalg.solve(np.linalg.cholesky(S),J@np.linalg.cholesky(T))
        price=information(B,noise)
        cov=noise**2*S
        direct=(np.linalg.slogdet(cov+J@T@J.T)[1]-np.linalg.slogdet(cov)[1])/(2*np.log(2))
        rotated=np.linalg.solve(np.linalg.cholesky(S),J@Q@np.linalg.cholesky(Q.T@T@Q))
        # Concatenate block contributions, retaining both cross terms.
        blocks=[slice(0,19),slice(19,21)]
        joint=sum(J[:,i]@T[i,j]@J[:,j].T for i in blocks for j in blocks)
        np.testing.assert_allclose(joint,J@T@J.T,atol=1.e-10)
        np.testing.assert_allclose([direct,information(rotated,noise)],price,atol=1.e-10,rtol=0)
        gain=information(B,noise/2)-price
        assert 0<=gain<=np.linalg.matrix_rank(B)
        checks.append(dict(noise=noise,rank=int(np.linalg.matrix_rank(B)),
                           precision_bits=price,increment_halving_noise=gain))
    # Independent standardised responses only. No physical data enter this example.
    demo=[]
    for noise in (1,.3,.1,.03,.01,.001):
        sm=information(np.eye(19),noise)
        gr=information(np.eye(2),noise)
        np.testing.assert_allclose(sm+gr,information(np.eye(21),noise))
        demo.append(dict(noise=noise,matter=sm,gravity=gr,joint=sm+gr,
                         increment_halving_noise=information(np.eye(21),noise/2)-sm-gr))
    # NIST SP 961, CODATA 2022. Treat reported uncertainty as a log-response
    # noise scale for illustration only. R_inf is derived. Do not sum these.
    codata=[]
    for name,value,error in (("G",6.67430e-11,.00015e-11),("alpha",7.2973525643e-3,.0000000011e-3),
                             ("R_inf",10973731.568157,.000012)):
        s=error/value
        codata.append(dict(quantity=name,value=value,uncertainty=error,relative=s,
                           log_prior_sd=1,precision_bits=math.log2(1+1/s**2)/2))
    report=dict(condition="conventional action notation, ASCII, four-byte length",
                header_bytes=len(HEADER)+4,sm_bytes=len(MATTER),junction_bytes=1,gr_bytes=len(GRAVITY),
                joined_bits=8*len(packet(0)),split_bits=8*len(packet(1)),sm_slots=SM,gr_slots=GR,
                independent_example=demo,codata_scales=codata,check_seed=11012027,checks=checks)
    (OUT/"action.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["joined_bits"],demo[2],codata)


def mass(lo,hi):
    if hi<=lo:return 0.
    # Avoid loss of significant digits by taking the nearer tail.
    return ndtr(-lo)-ndtr(-hi) if lo>0 else ndtr(hi)-ndtr(lo)


def hard():
    # Uniform independent measurement noise in +/- e*s. Its normalisation
    # cancels between all candidates at the same e. Priors remain continuous.
    _,y,s=responses()
    x=y-1
    plans=list(partitions(len(y)))
    counts=np.bincount([1+max(p) for p in plans])
    bounds={"fixed":float(np.max(abs(x)/s)), "common":float(lower(x,s)),
            "probe":float(lower(x[1:],s[1:]))}
    assert bounds["probe"] < 1 < bounds["common"] < bounds["fixed"]
    rows=[]
    for e in (.5,.58,.75,1.,1.25,1.4,1.41,1.43,1.44,1.5,2.,3.):
        for tau in (.0001,.001,.01,.1,1.):
            for word in [None]+plans:
                k=1+max(word) if word else 0
                p=np.asarray(word)
                feasible=bool(k or e>=bounds["fixed"])
                logp=0.
                for block in range(k):
                    z=p==block
                    lo,hi=max(x[z]-e*s[z]),min(x[z]+e*s[z])
                    feasible=feasible and lo<=hi
                    # Stable Gaussian CDF difference even for narrow priors.
                    a,b=lo/tau,hi/tau
                    if a>=b:logp=-np.inf;break
                    if a>0:a,b=-b,-a
                    if b < -9:
                        from scipy.special import log_ndtr
                        lb=log_ndtr(b)
                        logp+=(lb+np.log(-np.expm1(log_ndtr(a)-lb)))/np.log(2)
                    else:
                        logp+=np.log2(mass(a,b))
                penalty=float(np.log2(counts[k])) if k else 0.
                price=-logp if feasible else np.inf
                rows.append(dict(e=e,tau=tau,k=k,group="".join(map(str,word)) if word else "fixed",
                                 feasible=int(feasible),if_given_bits=price,block_bits=penalty,net_bits=price+penalty))
    write(OUT/"hard.tsv",rows)
    short=[]
    for e,tau in sorted(set((z["e"],z["tau"]) for z in rows)):
        eligible=[z for z in rows if z["e"]==e and z["tau"]==tau]
        winner=min(eligible,key=lambda q:q["net_bits"])
        def cost(group):return next(z["if_given_bits"] for z in eligible if z["group"]==group)
        assert np.isfinite(cost("00000"))==(e>bounds["common"])
        assert np.isfinite(cost("01111"))==(e>bounds["probe"])
        short.append(dict(e=e,tau=tau,fixed=cost("fixed"),common=cost("00000"),probe=cost("01111"),
                          best_k=winner["k"],group=winner["group"],net_bits=winner["net_bits"]))
    write(OUT/"hard_summary.tsv",short)
    # Null for the apparent need to separate the two specified families.
    seed=120701
    xx=np.random.default_rng(seed).normal(size=(100000,5))*s
    common=lower(xx,s)
    probes=lower(xx[:,1:],s[1:])
    results=dict(thresholds=bounds,seed=seed,n=len(xx),
                 common_fails_at_one=float(np.mean(common>1)),
                 split_only_at_one=float(np.mean((common>1)&(probes<=1))),
                 common_at_least_observed=float(np.mean(common>=bounds["common"])))
    (OUT/"hard_null.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    action()
    hard()
