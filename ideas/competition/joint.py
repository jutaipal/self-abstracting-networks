"""A single Hasse transform scores every supported nested pair jointly."""
from functools import lru_cache
import numpy as np
import deep
import recover as rec
from recording import sharpen
from run import write


@lru_cache(None)
def pairs(d):
    import itertools
    if not 1<=d<=10:
        raise ValueError('This small exhaustive benchmark supports 1 to 10 factors')
    nodes,arity = rec.dictionary(d)
    weights = 3**np.arange(d-1,-1,-1)
    pairs = []
    for k in range(2,min(5,d)+1):
        children = np.flatnonzero(arity==k)
        axes = np.nonzero(nodes[children]!=2)[1].reshape(-1,k)
        replace = ((2-nodes[children])*weights)[np.arange(len(children))[:,None],axes]
        masks = np.array(list(itertools.product((0,1),repeat=k)))[1:-1]
        parents = children[:,None]+replace@masks.T
        pairs.append((parents.ravel(),np.repeat(children,len(masks))))
    if not pairs:
        return np.empty(0,dtype=int),np.empty(0,dtype=int)
    return tuple(np.concatenate(a) for a in zip(*pairs))


def fit(bits,y,first=False):
    """Select an intercept, one conjunction, or one ancestor and one strict descendant."""
    n,d = bits.shape
    rules,k = rec.dictionary(d)
    a,b = pairs(d)
    f = y-y.mean()
    total = f@f
    count = rec.zeta(bits,np.ones(n))
    sums = rec.zeta(bits,f)
    # Description length heuristic. Encode family, positions and signs, then the coefficients.
    import math
    def length(arity):
        return np.log(np.array([math.comb(d,i) for i in range(d+1)]))[arity]+arity*np.log(2.)
    def score(explained,extra,code):
        return n*np.log(np.maximum(total-explained,1e-10*n)/n)+extra*np.log(n)+2*code
    lead = -1
    best,choice = score(0,0,0),[]
    j = np.flatnonzero((count>=4)&(n-count>=4))
    if len(j):
        gain = sums[j]**2*(1/count[j]+1/(n-count[j]))
        cost = score(gain,1,length(k[j])+np.log(d))
        i = np.argmin(cost)
        lead = j[i]
        if cost[i]<best:
            best,choice = cost[i],[j[i]]
    keep = (count[b]>=4)&(count[a]-count[b]>=4)&(n-count[a]>=4)
    if first:
        keep &= (a==lead)
    a,b = a[keep],b[keep]
    if len(b):
        gain = (sums[b]**2/count[b]+(sums[a]-sums[b])**2/(count[a]-count[b])
                +sums[a]**2/(n-count[a]))
        code = np.log(d)+length(k[b])+np.log(2.**k[b]-2)
        cost = score(gain,2,code)
        i = np.argmin(cost)
        if cost[i]<best:
            choice = [a[i],b[i]]
    nodes = rules[choice]
    h = np.column_stack((np.ones(n),rec.fire(bits,nodes)))
    return nodes,np.linalg.lstsq(h,y,rcond=None)[0]


def adaptive(bits,pred):
    """Choose between the nested fit and an unrestricted sparse proposal. No family label."""
    import math
    n,d = bits.shape
    def cost(model):
        nodes,beta = model
        err = rec.predict(bits,nodes,beta)-pred
        k = (nodes!=2).sum(1)
        code = sum(np.log(d*math.comb(d,int(i)))+i*np.log(2.) for i in k)
        if len(k)==2 and rec.implies(nodes[1],nodes[0]):
            code = np.log(d*math.comb(d,int(k[1])))+k[1]*np.log(2.)+np.log(2.**k[1]-2)
        return n*np.log(max(err@err/n,1e-10))+len(k)*np.log(n)+2*code
    return min([fit(bits,pred),rec.fit(bits,pred)],key=cost)


def one(seed,size,noise,kind,extra=False):
    x,clean,probe = rec.trial.task(seed,5,'dense')
    if kind in ('random_split','independent','overlap'):
        import itertools
        rng = np.random.default_rng(seed+876)
        bits = np.array(list(itertools.product((-1.,1.),repeat=8)))
        if kind=='random_split':
            bits = rng.permutation(bits)
        else:
            parity = bits.prod(1)
            bits = np.vstack([rng.permutation(bits[parity==sign]) for sign in (1,-1)])
        eff = rec.trial.effects(bits)
        if kind=='independent':
            eff[:,1] = (bits[:,2:6]>0).all(1)-.0625
        if kind=='overlap':
            eff[:,1] = (bits[:,1:5]>0).all(1)-.0625
        rot = np.linalg.qr(rng.normal(size=(136,136)))[0]
        tags = rng.standard_normal((128,128))
        t = 5*(tags-tags.mean(0))@rot[8:]/np.sqrt(128)
        x = bits[:128]@rot[:8]+t
        clean = eff[:128]@[2.,-3.]
        probe = bits[128:]@rot[:8],t,eff[128:]
    rng = np.random.default_rng(seed+516)
    if kind=='null':
        y = rng.permutation(clean)
    else:
        y = clean+noise*rng.normal(size=len(x))
    a,t,eff = probe
    xt = np.vstack([a+rng.permutation(t) for _ in range(8)])
    truth = np.tile(eff,(8,1))
    x,y,t = x[:size],y[:size],t[:size]
    swaps = np.stack([x-t+rng.permutation(t) for _ in range(2)])
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pred = deep.forward(x,net)[1]
    mat,mean,_ = rec.factors(x,net[0][0],'paired',seed,swaps)
    mat = sharpen(x,mat,mean,3)
    bits,test = (x-mean)@mat>0,(xt-mean)@mat>0
    result = []
    for method,fn in [('greedy',rec.fit),('parent_first',lambda a,b:fit(a,b,True)),('joint',fit),('adaptive',adaptive)]:
        if method=='adaptive' and not extra:
            continue
        rules,beta = fn(bits,pred)
        p = rec.predict(test,rules,beta)
        m = rec.measure_rule(test,rules,beta,truth)
        if kind=='null':
            m.update(risk=np.mean(p*p),rare='',parent='',exception='',nested='',
                     hit_parent='',hit_child='')
        result.append(dict(seed=seed,size=size,noise=noise,kind=kind,rank=mat.shape[1],method=method,**m))
    return result


if __name__=='__main__':
    settings = [(128,sd,'rule') for sd in (0.,.5,1.)]+[(96,.5,'rule'),(128,0.,'null')]
    write('joint.tsv',[r for s in range(10201,10225) for args in settings for r in one(s,*args)])

    write('holdout.tsv',[r for s in range(10241,10265)
                         for kind in ('random_split','independent') for r in one(s,128,.5,kind)])

    write('adaptive.tsv',[r for s in range(10281,10305)
                          for kind in ('rule','random_split','independent','overlap','null')
                          for r in one(s,128,0. if kind=='null' else .5,kind,extra=True)])
