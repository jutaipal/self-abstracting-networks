"""Independent score families with exchangeable unlabelled candidates."""
from dataclasses import dataclass,asdict
import numpy as np
from fog_model import activate, fit, MODES

@dataclass(frozen=True)
class Setting:
    case: str
    n: int = 1024
    ratio: float = 48.
    rho: float = .90
    error: float = .22
    tau: float = 1.
    noise: float = .20
    families: int = 6
    satellites: int = 8
    null: bool = False
    permute: bool = False

PANEL = [Setting("primary"),Setting("low",ratio=4),Setting("high",ratio=120),
         Setting("separated",rho=.35),Setting("accurate",error=0),
         Setting("rare",tau=1.65),Setting("small",n=256),Setting("large",n=4096),
         Setting("hard4",n=256,ratio=4,rho=.97,tau=1.65),
         Setting("hard120",n=256,ratio=120,rho=.97,tau=1.65),
         Setting("null",null=True),Setting("permuted",permute=True)]


def settings(sweep=False):
    if not sweep:
        return PANEL
    table = list(PANEL)
    seen = {tuple(list(asdict(s).values())[1:]) for s in table}
    for n in (256,1024,4096):
        for ratio in (4,12,48,120):
            for rho in (.6,.9,.97):
                for tau in (1.,1.65):
                    setting = Setting(f"n{n}_r{ratio}_c{rho}_t{tau}",n=n,ratio=ratio,rho=rho,tau=tau)
                    if tuple(list(asdict(setting).values())[1:]) not in seen:
                        table.append(setting)
    return table


def generate(seed,p):
    # Independent streams keep validation and test draws fixed across training sizes.
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    rng = streams[0]
    f,l = p.families,p.satellites
    family = np.repeat(np.arange(f),l)
    truth = np.arange(f)*l+rng.integers(l,size=f)
    known = rng.choice(truth,f//2,replace=False)
    rest = rng.permutation(np.setdiff1d(np.arange(f*l),known))
    order = np.r_[known,rest]
    parent = family[order]
    live = np.isin(order,truth)
    k = f+len(known)
    ids = np.r_[np.arange(f),f+np.flatnonzero(live)]
    angles = p.error*rng.choice([-1.,1.],size=len(ids))
    # A weak detector can be made more or less correlated with its parent.
    angles[f:] *= .45
    unit = lambda a: a/np.linalg.norm(a,axis=1,keepdims=True)
    profile = unit(rng.normal(size=(f,3)))
    ortho = rng.normal(size=(f,3))
    ortho = unit(ortho-(ortho*profile).sum(1,keepdims=True)*profile)
    weak = .96*profile+.28*ortho
    b = np.vstack((p.ratio*profile,weak[parent[live]]*(0 if p.null else 1)))
    def scores(r,n):
        # Draw row-major blocks so small training sets nest inside large ones.
        all_draws = r.normal(size=(n,2*f+f*l+3))
        x,u = all_draws[:,:f],all_draws[:,f:2*f]
        z = all_draws[:,2*f:-3][:,order]
        t = np.sqrt(1-p.rho*p.rho)
        xx = np.column_stack((x,p.rho*x[:,parent]+t*z))
        uu = np.column_stack((u,t*x[:,parent]-p.rho*z))
        signal = activate(xx[:,ids],uu[:,ids],angles,p.tau)[0] @ b
        return xx,uu,signal+p.noise*all_draws[:,-3:],signal
    train = scores(streams[1],p.n)[:3]
    val = scores(streams[2],512)[:3]
    test = scores(streams[3],1024)
    if p.permute:
        train = (*train[:2],streams[4].permutation(train[2]))
        val = (*val[:2],streams[4].permutation(val[2]))
    # Replace the private latent of each satellite, leaving its parent fixed.
    r = streams[5].normal(size=(len(test[0]),len(order)))
    t = np.sqrt(1-p.rho*p.rho)
    xp = p.rho*test[0][:,parent]+t*r
    up = t*test[0][:,parent]-p.rho*r
    def diff(x,u,w):
        return activate(x,u,w,p.tau)[0]
    dx = diff(xp[:,live],up[:,live],angles[f:])-diff(test[0][:,ids[f:]],test[1][:,ids[f:]],angles[f:])
    target = dx[:,:,None]*b[None,f:,:]
    return train,val,test,k,(ids,angles),live,xp,up,target


def evaluate(seed,p,steps=8):
    train,val,(x,u,y,mu),k,oracle,live,xp,up,target = generate(seed,p)
    f = p.families
    scale = np.mean((y-train[2].mean(0))**2)
    cutoff = k-f
    # The aggregate test variance in the direction of independent
    # satellite replacements is evaluated below. No truth enters fitting.
    affected = np.mean(np.sum(target**2,axis=1))
    for mode in MODES:
        w,b,offset,ids,ridge,seconds = fit(mode,train,val,k,p.tau,
                                          oracle if mode=="oracle" else None,steps)
        h = activate(x[:,ids],u[:,ids],w,p.tau)[0]
        pred = h@b+offset
        at = ids[f:]-f
        delta = activate(xp[:,at],up[:,at],w[f:],p.tau)[0]-h[:,f:]
        effect = np.zeros((len(x),len(live),3))
        effect[:,at] = delta[:,:,None]*b[None,f:,:]
        err = np.mean((effect[:,live]-target)**2,axis=(0,2))
        power = np.mean(target**2,axis=(0,2))
        def skill(sl):
            return float(1-err[sl].sum()/power[sl].sum()) if power[sl].sum()>0 else None
        null_mse = np.mean(effect[:,~live]**2)
        metrics = dict(seed=seed,case=p.case,mode=mode,n=p.n,
                       r2=1-np.mean((pred-y)**2)/scale,excess=np.mean((pred-mu)**2),
                       known_skill=skill(slice(0,cutoff)),hidden_skill=skill(slice(cutoff,None)),
                       recovered=int(np.sum(err[cutoff:]<power[cutoff:])),
                       weak_power=power[cutoff:].mean(),hidden_mse=err[cutoff:].mean(),
                       null_mse=null_mse,intervention_skill=(1-(err.sum()+null_mse*(~live).sum())/affected) if affected>0 else None,live_response=np.mean(effect[:,live]**2),
                       ridge=ridge,seconds=seconds)
        if not all(np.isfinite(v) for key,v in metrics.items() if key not in ("case","mode") and v is not None):
            raise FloatingPointError(f"Nonfinite result for {seed}, {p.case}, {mode}")
        yield metrics
