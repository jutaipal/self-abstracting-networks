"""Use crossed recording indices instead of the incoming weights for factor recovery."""
import numpy as np
import deep
import trial
import recover as rec
from run import write


def design(perms):
    """One incidence row touches one state and one identity. Require a connected graph."""
    n = perms.shape[1]
    eye = np.eye(n)
    d = np.column_stack((np.tile(eye,(len(perms),1)),eye[perms.ravel()]))
    left,s,right = np.linalg.svd(d,full_matrices=False)
    if np.count_nonzero(s>1e-9*s[0])!=2*n-1:
        return None
    return (right[:-1].T/s[:-1])@left[:,:-1].T


def components(operator,h):
    state,tag = np.split(operator@h,2)
    return state-state.mean(0),tag-tag.mean(0),h.mean(0)


def retrieve(x,state,tag,mean,rank):
    """Decode an unknown familiar ID using only the part orthogonal to the state span."""
    v = np.linalg.svd(state,full_matrices=False)[2][:rank]
    def project(a):
        return a-(a@v.T)@v
    t = project(tag)
    match = np.argmax(2*project(x-mean)@t.T-(t*t).sum(1),axis=1)
    return x-mean-tag[match],match


def sharpen(s,mat,center,rounds):
    # Symmetric cubic fixed point on the whitened subspace. Resolve scaling by a polar step.
    base = (s-center)@mat
    r = np.eye(mat.shape[1])
    for _ in range(rounds):
        x = base@r
        u,_,v = np.linalg.svd(3*r-base.T@(x**3)/len(x),full_matrices=False)
        r = u@v
    return mat@r


def recordings(seed,scale,probes=False):
    x,y,probe = trial.task(seed,scale,'dense')
    n = len(x)
    rng = np.random.default_rng(seed+22900)
    perms = np.stack([np.arange(n),rng.permutation(n),rng.permutation(n)])
    a,t,eff = probe
    xx = np.vstack([x-t+t[i] for i in perms])
    assert np.allclose(xx[n:],trial.pair_inputs(x,t,seed)[:2].reshape(2*n,-1))
    pinv = design(perms)
    if pinv is None:
        return []
    test_rng = np.random.default_rng(2*seed)
    ids = np.concatenate([test_rng.permutation(n) for _ in range(8)])
    states = np.tile(a,(8,1))
    truth = np.tile(eff,(8,1))
    # Novel IDs have the same distribution, in the original rotated nuisance span.
    # Recover the orthogonal rotation through the generator's random stream.
    rng = np.random.default_rng(seed)
    rng.permutation(n)
    rng.permutation(n)
    rot = np.linalg.qr(rng.normal(size=(n+8,n+8)))[0]
    novel = test_rng.normal(size=(len(ids),n))@rot[8:]*(scale/np.sqrt(n))
    assert np.max(abs(novel@a.T))<1e-10
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pred = deep.forward(x,net)[1]
    w,b = net[0]
    rows = []
    methods = [('drive',lambda z:z,0),('relu',lambda z:np.maximum(z,0.),0),
               ('gate',lambda z:(z>0).astype(float),0)]
    if probes:
        # Maximal observed *positive* firing per unit, from the training views only.
        high = np.maximum(xx@w+b,0.).max(0)
        methods = [('shift1',lambda z:np.maximum(z+high,0.),0),
                   ('shift2',lambda z:np.maximum(z+2*high,0.),0),
                   ('shift1_refine',lambda z:np.maximum(z+high,0.),3),
                   ('relu_refine',lambda z:np.maximum(z,0.),3)]
        for bits in (4,8,12):
            # Uniform quantisation is equivalent to binary search with adaptive thresholds.
            step = 32./(2**bits)
            fn = lambda z,step=step: np.clip(step*(np.ceil(z/step)-.5),-16+step/2,16-step/2)
            methods.extend([(f'bits{bits}',fn,0),(f'bits{bits}_refine',fn,3)])
    for name,fn,rounds in methods:
        # Only firing measurements, recording labels and the network's stored responses below.
        h = fn(xx@w+b)
        s,tags,mean = components(pinv,h)
        residual = h-(s[None,:,:]+tags[perms]+mean).reshape(h.shape)
        lack = np.linalg.norm(residual)/np.linalg.norm(h-mean)
        # All three probes get the same favourable eight-dimensional budget.
        mat,center,defect = rec.factors(s,np.eye(s.shape[1]),'drive',seed)
        mat = sharpen(s,mat,center,rounds)
        defect = np.mean((np.abs((s-center)@mat)-1)**2)
        rules,beta = rec.fit((s-center)@mat>0,pred)
        for domain,tag in [('known',t[ids]),('novel',novel)]:
            if probes and domain=='known':
                continue
            observed = fn((states+tag)@w+b)
            anchored = fn((x[0]-t[0]+tag)@w+b)
            inferred,match = retrieve(observed,s,tags,mean,8)
            for mode,test in [('raw',observed-mean),('memory',inferred),
                              ('anchor',observed-anchored+s[0])]:
                if probes and mode!='anchor':
                    continue
                stats = rec.measure_rule((test-center)@mat>0,rules,beta,truth)
                rows.append(dict(seed=seed,scale=scale,signal=name,domain=domain,
                                 method=mode,defect=defect,nonadditive=lack,
                                 id_hit=float(np.mean(match==ids)) if domain=='known'
                                 and mode=='memory' else '',**stats))
    return rows


if __name__=='__main__':
    write('probe.tsv',[row for s in range(10151,10163) for k in (1,5,10,15)
                       for row in recordings(s,k,True)])
    write('recording.tsv',[row for s in range(10131,10143) for k in (1,5,10,15)
                           for row in recordings(s,k)])
