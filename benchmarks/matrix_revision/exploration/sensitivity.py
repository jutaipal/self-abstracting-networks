"""Post hoc mechanism and numerical diagnostics. All seeds from confirmation."""
from pilot import *
from unittest.mock import patch
from attention import product_inverse,revise_anchor
from joint import attend_bank
from itertools import product


def conditioning():
    data=[]
    p=DEV[2]
    for seed in range(7101,7117):
        train,_,_,k,*_=generate(seed,p)
        def inspect(depth):
            trace=[]
            def record(a):
                c=product_inverse(a,depth)
                s=1/np.sqrt(a.diagonal())
                cond=np.linalg.cond(a*s[:,None]*s)
                residual=np.linalg.norm(a@c-np.eye(len(a)),ord=2)
                trace.append((cond,residual,len(a)))
                return c
            with patch("joint.product_inverse",record):
                r=next(measure(seed,p,("tangent",)))
            return r,trace
        ref=next(measure(seed,p,("exact",)))
        for depth in (18,26,34):
            r,trace=inspect(depth)
            worst=max(trace,key=lambda t:t[1])
            data.append(dict(seed=seed,depth=depth,largest_scaled_cond=max(t[0] for t in trace),
                             residual=worst[1],dimension=worst[2],
                             delta_mse=r["excess"]-ref["excess"],delta_net=r["net"]-ref["net"]))
    return data


def blocks():
    out=[]
    for seed in range(7101,7117):
        for case,source in (("edge",generate),("wide",shifted)):
            train,_,(x,u,_,_),k,(ids,ang),live,xp,up,target=source(seed,edge)
            xx,uu,yy=train
            y=fm.centre(yy)
            w=np.zeros(k)
            for _ in range(6):
                w=revise_anchor(xx[:,:k],uu[:,:k],y,w,edge.tau,product_inverse)
            h,d=map(fm.centre,activate(xx[:,:k],uu[:,:k],w,edge.tau))
            a=fm.centre(activate(xx[:,k:],uu[:,k:],0,edge.tau)[0])
            _,prob=attend_bank(np.column_stack((h,d)),y,a[:,:,None],np.zeros(1))
            f=edge.families
            at=ids[k:]-f
            truth=target[:,k-f:]
            data=[dict(case=case,seed=seed,candidate=int(j),initial_prob=prob[j-k],
                       power=np.mean(truth[:,i]**2)) for i,j in enumerate(ids[k:])]
            for mode in ("screen","tangent","damped","still"):
                w,b,_=joint(train,k,edge.tau,mode)
                z=activate(x[:,ids[k:]],u[:,ids[k:]],w[ids[k:]],edge.tau)[0]
                zz=activate(xp[:,at],up[:,at],w[ids[k:]],edge.tau)[0]
                err=np.mean(((zz-z)[:,:,None]*b[ids[k:]]-truth)**2,axis=(0,2))
                for r,v in zip(data,err):r[mode]=v
            out.extend(data)
    return out


def contrasts(folder):
    rows=list(csv.DictReader((folder/"raw.tsv").open(),delimiter="\t"))
    ix={(r["case"],r["mode"],int(r["seed"])):r for r in rows}
    rng=np.random.default_rng(7559)
    reps=rng.integers(16,size=(10000,16))
    out=[]
    signs=np.array(list(product([-1,1],repeat=16)),dtype=float)
    for mode in ("screen","still","damped"):
        for key in ("excess","net","hidden","angle","null_mse"):
            def effect(case):
                return np.array([float(ix[case,"tangent",s][key])-float(ix[case,mode,s][key]) for s in range(7101,7117)])
            delta=effect("wide")-effect("edge")
            lo,hi=np.quantile(delta[reps].mean(1),[.025,.975])
            # Exact two-sided paired sign test on the interaction, omitting ties.
            z=np.sign(delta)
            p=np.mean(np.abs(signs@z)>=abs(z.sum()))
            out.append(dict(minus=mode,metric=key,wide_minus_edge=delta.mean(),lo=lo,hi=hi,
                            positive=(delta>0).sum(),negative=(delta<0).sum(),sign_p=p))
    return out


if __name__=="__main__":
    path=Path("confirm")
    for name,func in (("interaction",lambda:contrasts(path)),("solver",conditioning),("mechanisms",blocks)):
        (path/(name+".tsv")).write_text(tsv(func()))
        print(name,flush=True)
