"""Blind EB gate decisions. No held-day target is passed to decision functions."""
from local import *
from dataclasses import dataclass
from contextlib import ExitStack

@dataclass
class Pack:
    b: np.ndarray
    d: np.ndarray
    y: np.ndarray
    keep: np.ndarray
    ab: np.ndarray

def bundle(study,R,ids,m,B,F,w):
    items=[];offset=0
    for j,i in enumerate(ids):
        x,y=R[i][m],R[i][1-m]
        b=x@B
        delta=correction(w,b,x@F)
        jj=np.random.default_rng(541+j).choice(len(x),min(len(x),256),replace=False)
        ab=pairs(study.depth[i],b)
        items.append((b,delta,y,jj+offset,ab+offset))
        offset+=len(x)
    return Pack(*(np.concatenate(t) for t in zip(*items)))

def native(screen,c):
    # Call the actual one-proposal Tier 0 gate. SC is frozen, so no fit is
    # performed in the target cohort. All screen and confirm barcodes are disjoint.
    sc=screen.keep;cc=c.keep
    groups=np.repeat(np.arange(len(cc)),c.y.shape[1])
    spec=MissionSpec("multiome","cross-assay prediction",primary_metric="mse")
    gate=Tier0Gatekeeper(spec,c.y[cc].ravel(),groups_confirm=groups,y_screen=screen.y[sc].ravel())
    p=PillarProposal(name='compose',role='2A_symbolic_asa',
           pred_screen=(screen.b[sc]+screen.d[sc]).ravel(),
           pred_confirm=(c.b[cc]+c.d[cc]).ravel(),struct_bits=4.,n_params=3,n_candidates_searched=2)
    ev=gate.evaluate_and_gate(p,cycle_idx=0)
    prior=inspect_effects(c.y[cc].ravel(),c.b[cc].ravel(),groups=groups)
    return ev,prior

def inv(y,p):
    t=y<=-1
    return float(np.mean(p[t]>=0)) if t.any() else 1.

def safeties(screen,c):
    ev,prior=native(screen,c)
    flags=set(ev.overfit_flags)
    neg0=inv(c.y,c.b)
    neg1=inv(c.y,c.b+c.d)
    e0=np.abs(c.y-c.b)
    e1=np.abs(c.y-c.b-c.d)
    tail_ratio=np.quantile(e1,.99)/np.quantile(e0,.99)
    severe=np.mean(e1>3)-np.mean(e0>3)
    basic=(ev.rejection_reasons==['overfit_hard_block(variant_effect_suppression)']
           and SUP in flags and ev.net_mdl_gain_bits>0)
    inherited=(NEG not in flags or NEG in prior['flags'])
    rel=(basic and not (flags-{SUP,NEG}) and inherited and neg1<=neg0
         and tail_ratio<=1.01 and severe<=.001)
    return dict(native=bool(ev.accepted),drop_only=bool(ev.accepted or (basic and flags=={SUP})),
             relative=bool(rel),flags=sorted(flags),before_flags=prior['flags'],
             reasons=list(ev.rejection_reasons),net_bits=ev.net_mdl_gain_bits,
             ratio=ev.overfit_report['effect_std_ratio'],prior_ratio=prior['effect_std_ratio'],
             negative_base=neg0,negative_sc=neg1,q99_ratio=tail_ratio,err3_change=severe)

def evidence(pack,gain,term):
    b,d,y=pack.b,pack.d,pack.y
    g=gain(y-b,d)
    a=contrasts(term,b,d,y,pack.ab)
    sd=np.linalg.norm(a)
    return g, g/np.mean((y-b)**2), a, a.sum()/sd if sd>1e-14 else 0.

def samples(c,gain,term,n,seed):
    g,r,a,z=evidence(c,gain,term)
    # Independent binary swaps within disjoint pairs. The randomisation
    # statistic is the gain centred by its orbit mean, in orbit SD units.
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,2,size=(n,len(a)),dtype=np.int8)
    vals=g-2*(draws@a)
    for j in [0,n-1]:
        y=shuffle(c,draws[j]).y
        np.testing.assert_allclose(vals[j],gain(y-c.b,c.d),rtol=1e-10,atol=1e-12)
    sd=np.linalg.norm(a)
    return g,r,z,vals,(vals-g+a.sum())/sd if sd>1e-14 else np.zeros(n),draws

def shuffle(c,bits):
    perm=np.arange(len(c.y))
    t=c.ab[bits.astype(bool)]
    perm[t]=t[:,::-1]
    return Pack(c.b,c.d,c.b+(c.y-c.b)[perm],c.keep,c.ab)

def empirical(g,null):
    return (1+int(np.count_nonzero(null>=g-1e-14)))/(1+len(null))

def decide(screen,c,eligible,gain,term,floor,threshold,seed):
    _,r,_,z=evidence(screen,gain,term)
    g,q,t,null,zn,_=samples(c,gain,term,3999,seed)
    p=empirical(g,null)
    safe=safeties(screen,c)
    passed=bool(eligible and r>0)
    original=bool(passed and safe['native'])
    base=bool(passed and q>0 and safe['relative'] and p<=ALPHA)
    decisions=dict(native=original,drop_only=bool(passed and safe['drop_only']),
         screen=passed,absolute=bool(original or (base and floor is not None and min(r,q)>floor)),
         local=bool(original or (base and min(z,t)>threshold)))
    return dict(internal=eligible,screen_gain=r,confirm_gain=q,screen_z=z,confirm_z=t,p=p,
         safety=safe,choice=decisions),null

def suppression_bound(c):
    # Enumerate both possible labels of each sampled nucleus. This is an
    # upper bound for the mean group SD ratio on EVERY swap allocation.
    other=shuffle(c,np.ones(len(c.ab),dtype=bool)).y
    i=c.keep
    denom=np.minimum(c.y[i].std(1),other[i].std(1))
    if denom.min()<=1e-6: return np.inf
    return np.mean((c.b[i]+c.d[i]).std(1)/denom)

def controls(screen,c,eligible,gain,term,floor,threshold,seed,kind):
    if kind=='centred':
        # Known-null sign control, conditional expectation exactly baseline.
        e=c.y-c.b
        i,j=c.ab.T
        u=np.zeros_like(e)
        u[i]=(e[i]-e[j])/2
        u[j]=-u[i]
        c=Pack(c.b,c.d,c.b+u,c.keep,c.ab)
    _,r,_,z=evidence(screen,gain,term)
    g,_,_,null,_,_=samples(c,gain,term,3999,seed)
    _,_,_,v,zz,draws=samples(c,gain,term,999,seed+50000)
    p=(1+len(null)-np.searchsorted(np.sort(null),v-1e-14))/(1+len(null))
    mse=np.mean((c.y-c.b)**2)
    passed=bool(eligible and r>0)
    common=(v>0)&(p<=ALPHA)&passed
    a=common&(r>(floor if floor is not None else np.inf))&(v>mse*(floor if floor is not None else np.inf))
    l=common&(z>threshold)&(zz>threshold)
    bound=suppression_bound(c)
    # Native cannot accept if every permutation triggers the hard suppression flag.
    native_accept=np.zeros(len(v),bool)
    checks=a|l
    if passed and bound>=.65:
        checks[:]=True
    for index in np.flatnonzero(checks):
        f=safeties(screen,shuffle(c,draws[index]))
        native_accept[index]=passed and f['native']
        a[index] &= f['relative']
        l[index] &= f['relative']
    return dict(n=len(v),native=int(native_accept.sum()),screen_only=int(passed)*len(v),
        suppress_bound=float(bound) if np.isfinite(bound) else None,positive=int(sum(v>0)),
        filter_count=int(common.sum()),absolute=int(sum(a|native_accept)),local=int(sum(l|native_accept)),
        extra_local=int(sum(l&~native_accept))),dict(ref=null,gain=v,p=p,z=zz,
              native=native_accept,added_local=l&~native_accept,added_abs=a&~native_accept)

def geometry(s,k,m,swap):
    others,te=s.split(k)
    tr=np.delete(np.array([0,3,5]),k)
    dates=np.sort(s.days[tr])
    if swap: dates=dates[::-1]
    screen,conf=[np.setdiff1d(np.flatnonzero(s.days==d),tr) for d in dates]
    np.testing.assert_array_equal(np.sort(np.r_[tr,screen,conf,te]),np.arange(7))
    assert not np.isin(s.days[te],s.days[others]).any()
    X,ids=s.panels('gate'+str(k),tr)
    R=s.centred(tr,X)
    B,F=s.maps(tr,R,m)
    return tr,screen,conf,te,ids,R,B,F

def freeze(root,out,workers,gain,floor,threshold):
    term,_=local_basis()
    out.mkdir(exist_ok=True,parents=True)
    rows=[];control={}; nulls={}
    for arm,strict,swap in [('primary',0,False),('strict',1,False),('swap',0,True)]:
        s=Study(root,'EB',strict)
        for k in range(3):
            for m,name in enumerate(NAMES):
                tr,screen,conf,te,ids,R,B,F=geometry(s,k,m,swap)
                w=workers[m]
                eligible=bool(w.sc.base_injection_accepted_)
                S=bundle(s,R,screen,m,B,F,w)
                C=bundle(s,R,conf,m,B,F,w)
                tag=f'{arm}_{k}_{m}'
                seed=7700+2*k+m
                info,reference=decide(S,C,eligible,gain,term,floor,threshold,seed)
                nulls[tag+'_ref']=reference
                if arm=='primary':
                    control[tag]={}
                    for u,key in enumerate(['paired','centred']):
                        record,arr=controls(S,C,eligible,gain,term,floor,threshold,seed+10000*(u+1),key)
                        control[tag][key]=record
                        nulls.update({tag+'_'+key+'_'+a:b for a,b in arr.items()})
                rows.append(dict(tag=tag,arm=arm,k=k,direction=name,day=s.times[k],m=m,
                    train=tr.tolist(),screen=screen.tolist(),confirm=conf.tolist(),test=te.tolist(),
                    panel=ids.tolist(),**info))
                # No held label is used by the worker or decision. Persist identical
                # inputs for each gate so the scorer cannot refit a candidate.
                for i in te:
                    x=R[i][m]
                    b,f=x@B,x@F
                    np.savez(out/f'{tag}_{i}.npz',one=b,full=f,sc=b+correction(w,b,f),cells=s.cells[i])
                print(tag,'frozen',flush=True)
    np.savez_compressed(out/'draws.npz',**nulls)
    for name,v in [('decisions',rows),('controls',control)]:
        (out/(name+'.json')).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
    with (out/'predictions.sha256').open('w') as f:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!='predictions.sha256':
                print(hashlib.sha256(p.read_bytes()).hexdigest(),' '+p.name,file=f)

if __name__=='__main__':
    neural,eb,out,ref=map(Path,sys.argv[1:5])
    workers,gain,floor=train(neural,out/'develop')
    threshold=calibrate(neural,out/'develop')
    for fname in ('rule.json','local.json','neural_null.npz'):
        assert (out/'develop'/fname).read_bytes()==(ref/fname).read_bytes(),fname
    freeze(eb,out/'frozen',workers,gain,floor,threshold)
