"""Open the AC lockbox only after committing selection. No model editing here."""
import gzip
import json
import numpy as np
from data import ROOT,STEP,SEEDS,MODES,read,save
from relations import affine,parse,fields,roots,decode_prediction
from forward import direct,response,decode,unpack,GAIN_BITS,SPAN
from simulate import mass


def rice(pred,actual,k):
    r = (np.rint(actual/STEP)-np.rint(np.clip(pred,-64,64)/STEP)).astype(np.int64)
    z = (r<<1) ^ (r>>63)
    return int(r.size*(1+k)+(z>>k).sum())


def regression(train,test):
    # Free similarity-polynomial baseline. Include both geometry channels.
    def design(data):
        x,_,ij,g = data
        ports,i,j,_ = direct(x,ij,g,True)
        z = np.stack(ports,axis=1)
        a,b = np.triu_indices(len(ports))
        gram = (z[:,a]*z[:,b]).sum(axis=2)
        types = np.hstack([np.ones((len(z),1)),np.eye(4)[i],np.eye(4)[j]])
        mat = np.concatenate([gram,types],axis=1)
        return (z.transpose(0,2,1)[:,:,:,None]*mat[:,None,None,:]).reshape(3*len(z),-1)
    theta = np.linalg.lstsq(design(train),response(train).ravel(),rcond=1e-10)[0]
    return (design(test)@theta).reshape(-1,3)


def reference(test,seed,m,e):
    x,_,ij,g = test
    (a,b,*_),i,j,_ = direct(x,ij,g,True)
    n = np.vstack([g[:,seed%2]]*2)
    return a-(1+e)*(m[j]/(m[i]+m[j]))[:,None]*np.sum(n*(a-b),axis=1,keepdims=True)*n


def error(w,m):
    return float(min(np.max(abs(w-m)),np.max(abs(w+m))))


def scalar_code(g,p,data):
    i,j,k,a,b,u,v = fields(data)
    if g["family"]!="rule":
        return (np.zeros(len(i)) if g["family"]=="zero" else a[:,2]),0
    z = parse(g["packet"])
    lo,hi = roots(z[None],data[0],i,j,u-a,affine(p))
    choose_low = abs(lo[0]-u[:,2])<abs(hi[0]-u[:,2])
    return np.where(choose_low,lo[0],hi[0]),len(i)


def syntax(f,seed):
    if f["kind"]!="typed" or f["base"]!=1:
        return False
    n = 2+seed%2
    return (f["signal"]==["mul",n,["dot",["sub",0,1],n]] and
            f["gain"]==["div",1,["add",0,1]])


def check(record,save_raw):
    seed,mode,sigma = [record[k] for k in ("seed","mode","sigma")]
    train,test = (read(seed,s,mode,sigma) for s in ("fit","test"))
    x,y,ij,g = test
    assert set(map(tuple,ij))=={(0,2)} and not np.any(np.all(train[2]==[0,2],axis=1))
    p,h = record["vector"],record["scalar"]
    f,z = record["forward"]["best"],record["blind"]["best"]
    i,j,k,a,b,u,v = fields(test)
    c = decode_prediction(p,test)
    scalar,extra = scalar_code(h,p,test)
    # A negative leakage check. Redact the unobserved exit before conditional prediction.
    redacted = y.copy()
    redacted[k,j] = np.nan
    np.testing.assert_array_equal(c,decode_prediction(p,(x,redacted,ij,g)))
    m = mass(seed)
    m /= m.max()
    linear = affine(p)
    quad = parse(h["packet"]) if h["family"]=="rule" else None
    diagonal = np.array([0,4,7,9])
    ok = quad is not None and np.all(quad[diagonal]!=0) and np.count_nonzero(quad)==4
    lp = 1. if linear is None else error(linear,m)
    eq = 1. if quad is None else error(quad,np.array(
        [m[a] if a==b else 0 for a,b in zip(*np.triu_indices(4))]))
    normal = 2+seed%2
    aform = syntax(f,seed)
    coef = -unpack(f["numbers"],GAIN_BITS,SPAN)[0] if f["kind"]=="typed" else np.nan
    elastic = 1.55 if mode=="lossy" else 2.
    target = response(test)
    predictions = dict(forward=decode(f,x,ij,g),blind=decode(z,x,ij,g),
        table=decode(record["forward"]["by_kind"]["table"],x,ij,g),
        copy=np.vstack([a,b]),regression=regression(train,test))
    if mode in ("elastic","lossy"):
        predictions["reference"] = reference(test,seed,m,elastic-1.)
    observed = predictions["forward"]
    # A paired counterfactual test. Identical x, different pre-contact geometry.
    flipped = g[:,::-1]
    alt = reference((x,y,ij,flipped),seed,m,elastic-1.)
    no_angle = decode(z,x,ij,flipped)
    np.testing.assert_array_equal(predictions["blind"],no_angle)
    if mode in ("elastic","lossy"):
        assert not np.allclose(alt,predictions["reference"])
    def rmse(e):
        return float(np.mean(e*e)**.5)
    save_raw.append(dict(mode=mode,sigma=sigma,actual=target,forward=observed,
        blind=predictions["blind"],regression=predictions["regression"],conditional=c))
    vbits = rice(c,v,p["k"])
    sbits = rice(scalar,u[:,2],h["k"])+extra
    fbits = rice(observed,target,f["k"])
    bbits = rice(no_angle,target,z["k"])
    def total(r):
        return r["model"]+r["data"]
    def edge(r):
        if not r["alternatives"]:
            return None
        return total(r["alternatives"]["joint"])-total(r["alternatives"]["separable"])
    return dict(seed=seed,mode=mode,sigma=sigma,vector=p["packet"][:10] or p["family"],
        scalar=h["packet"][:10] or h["family"],momentum=int(linear is not None),
        kinetic=int(ok),p_accurate=int(lp<=.05),e_accurate=int(ok and eq<=.05),
        p_error=lp if linear is not None else None,e_error=eq if quad is not None else None,
        any_vector=int(p["family"]=="rule"),any_scalar=int(h["family"]=="rule"),
        cross_control=int(p["packet"][:10]=="1111010000"),
        normal=int(f["signal"]==["mul",normal,["dot",["sub",0,1],normal]]),
        structure=int(aform),coefficient=float(coef) if np.isfinite(coef) else None,
        joint=int(aform and lp<=.05 and abs(coef-elastic)<=.1),
        p_net=p["net"],e_net=h["net"],p_gain_joint=edge(p),e_gain_joint=edge(h),
        p_double=int(affine(record["vector_double"]) is not None),
        e_double=int(record["scalar_double"]["packet"][:10]=="1000100101"),
        f_double=int(syntax(record["forward"]["double"],seed)),
        f_model=f["model"],f_residual=f["data"],f_saving=total(z)-total(f),
        table_saving=total(record["forward"]["by_kind"]["table"])-total(f),
        ac_vector_residual=vbits,ac_scalar_residual=sbits,ac_forward_residual=fbits,
        ac_blind_residual=bbits,ac_saving_bpc=(bbits-fbits)/target.size,
        ac_conditional=rmse(v-c),ac_conditional_copy=rmse(v-b),
        ac_catastrophic=int(np.sum(np.max(abs(observed-target),axis=1)>.5)),
        **{"ac_"+key:rmse(pred-target) for key,pred in predictions.items()})


def main():
    models = json.loads(gzip.decompress((ROOT/"models.json.gz").read_bytes()))
    assert len(models)==len(SEEDS)*len(MODES)
    stats = []
    for seed in SEEDS:
        raw = []
        for record in models:
            if record["seed"]==seed:
                stats.append(check(record,raw))
        np.savez_compressed(ROOT/f"answers{seed}.npz",
            **{key:np.array([r[key] for r in raw]) for key in raw[0]})
    save("metrics.tsv",stats)
    summary = []
    for mode,s in MODES:
        group = [r for r in stats if r["mode"]==mode and r["sigma"]==s]
        assert len(group)==len(SEEDS)
        r = dict(mode=mode,sigma=s)
        for name in ("momentum","kinetic","p_accurate","e_accurate","normal","structure","joint",
                     "any_vector","any_scalar","cross_control","p_double","e_double","f_double","ac_catastrophic"):
            r[name] = sum(t[name] for t in group)
        for name in ("p_net","e_net","p_gain_joint","e_gain_joint","f_model","f_residual",
                     "f_saving","table_saving","ac_saving_bpc","coefficient","p_error","e_error"):
            vals = [t[name] for t in group if t[name] is not None]
            r[name] = float(np.median(vals)) if vals else None
        for name in ("ac_forward","ac_blind","ac_regression","ac_table","ac_copy","ac_reference",
                     "ac_conditional","ac_conditional_copy"):
            r[name] = float(np.mean([t[name]**2 for t in group])**.5) if name in group[0] else None
        summary.append(r)
    save("summary.tsv",summary)


if __name__=="__main__":
    main()
