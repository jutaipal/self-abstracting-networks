"""Extract binary factors of a distributed preactivation, then fit Hasse conjunctions."""
import argparse
import functools
import numpy as np
import deep
import trial
from run import write
from incidence import score


def subspace(x,w,mode,paired=None,width=10):
    """All directions fitted to training inputs. Each column of w is an incoming neuron."""
    xc = x-x.mean(0)
    if mode.startswith('drive'):
        # Control with the same known eight dimensions but no input filtering.
        _,_,v = np.linalg.svd(xc@w,full_matrices=False)
        return w@v[:8].T,8
    if mode.startswith('paired'):
        # Keep the complement of observed identity changes. No tag indices are needed.
        diff = (paired-x).reshape(-1,x.shape[1])
        _,s,v = np.linalg.svd(diff,full_matrices=False)
        null = v[s<1e-9*s[0]].T
        # A disconnected set of permutations can leave extra constant directions.
        if not null.size:
            raise ValueError('No invariant direction found')
        _,s,v = np.linalg.svd(xc@null,full_matrices=False)
        d = min(width,int((s>1e-9*s[0]).sum()))
        p = null@v[:d].T
    else:
        _,s,v = np.linalg.svd(xc,full_matrices=False)
        # Limit the cost of a ternary lattice. Exclude the final centring zero.
        ratios = s[:width]/np.maximum(s[1:width+1],1e-12)
        d = 1+int(np.argmax(ratios))
        p = v[:d].T
    return (p if mode.endswith('input') else p@(p.T@w)),d


def factors(x,w,mode,seed,paired=None):
    """Whiten projected preactivations and diagonalise one fourth-order contraction."""
    filtered,d = subspace(x,w,mode,paired)
    mean = x.mean(0)
    a = (x-mean)@filtered
    _,s,v = np.linalg.svd(a,full_matrices=False)
    if not d or s[d-1]<1e-10*s[0]:
        raise ValueError('Projected rank is too small')
    mat = filtered@v[:d].T*(np.sqrt(len(x))/s[:d])
    h = (x-mean)@mat
    if not mode.endswith('white'):
        rng = np.random.default_rng(seed+1721)
        r = rng.normal(size=d)
        r /= np.linalg.norm(r)
        t = (h.T*((h@r)**2))@h/len(x)-np.eye(d)-2*np.outer(r,r)
        _,rotation = np.linalg.eigh(t)
        mat = mat@rotation
    response = (x-mean)@mat
    binary_defect = float(np.mean((np.abs(response)-1)**2))
    return mat,mean,binary_defect


@functools.lru_cache(None)
def dictionary(d):
    nodes = np.indices((3,)*d,dtype=np.int8).reshape(d,-1).T
    return nodes,(nodes!=2).sum(1)


def zeta(bits,values):
    """Sum all partial assignments from a binary table without a dense design matrix."""
    n,d = bits.shape
    idx = bits.astype(int)@(1<<np.arange(d-1,-1,-1))
    a = np.bincount(idx,weights=values,minlength=2**d).reshape((2,)*d)
    for j in range(d):
        a = np.concatenate([a,a.sum(axis=j,keepdims=True)],axis=j)
    return a.ravel()


def fire(bits,nodes):
    return ((bits[:,None,:]==nodes[None,:,:])|(nodes[None,:,:]==2)).all(2).astype(float)


def fit(bits,y,arity_cost=True,rounds=4):
    """Fit an intercept and a short list of conjunctions to a stored response."""
    n,d = bits.shape
    nodes,arity = dictionary(d)
    counts = zeta(bits,np.ones(n))
    eligible = (counts>=4)&(counts<=n-4)&(arity>0)
    chosen = []
    h = np.ones((len(y),1))
    beta = np.array([y.mean()])
    r = y-y.mean()
    # Each orthonormal column removes one component of the candidate norm.
    residual_norm2 = counts-counts**2/n
    for _ in range(rounds):
        if r@r<1e-15:
            break
        sums = zeta(bits,r)
        gain = np.where(eligible & (residual_norm2>1e-8),
                        sums*sums/np.maximum(residual_norm2,1e-8),-np.inf)
        rank = gain/np.maximum(arity,1) if arity_cost else gain
        j = int(np.argmax(rank))
        # A fixed model-selection heuristic, not a significance guarantee.
        if gain[j] <= (r@r)*2*np.log(n*len(nodes))/n:
            break
        chosen.append(j)
        extra = fire(bits,nodes[[j]])[:,0]
        direction = extra-h@np.linalg.lstsq(h,extra,rcond=None)[0]
        direction /= np.linalg.norm(direction)
        residual_norm2 -= zeta(bits,direction)**2
        eligible[j] = False
        h = np.column_stack((h,extra))
        beta = np.linalg.lstsq(h,y,rcond=None)[0]
        r = y-h@beta
    return nodes[chosen],beta


def predict(bits,nodes,beta):
    return beta[0]+fire(bits,nodes)@beta[1:]


def implies(child,parent):
    return bool(np.all((parent==2)|(child==parent)) and np.any(child!=parent))


def compiled(coords,nodes,beta):
    """A ReLU implementation on binary coordinates (0,1)."""
    signs = np.where(nodes==2,0,2*nodes.astype(int)-1)
    biases = 1-(nodes==1).sum(1)
    return beta[0]+np.maximum(coords@signs.T+biases,0.)@beta[1:]


def make(seed,scale,code,noise=0.,null=False):
    x,clean,probe = trial.task(seed,scale,code)
    rng = np.random.default_rng(seed+1932)
    y = (rng.permutation(clean) if null else clean)+noise*rng.normal(size=len(x))
    swaps = trial.pair_inputs(x,probe[1],seed)
    a,t,eff = probe
    test_rng = np.random.default_rng(2*seed)
    test = np.vstack([a+test_rng.permutation(t) for _ in range(8)])
    return x,y,swaps,test,np.tile(eff,(8,1))


def measure_rule(bits,nodes,beta,eff):
    pred = predict(bits,nodes,beta)
    active = fire(bits,nodes)>0
    parent = np.flatnonzero((active==(eff[:,0:1]>0)).all(0))
    child = np.flatnonzero((active==(eff[:,1:2]>0)).all(0))
    pair = any(implies(nodes[b],nodes[a]) for a in parent for b in child)
    return dict(**score(pred,eff),rules=len(nodes),hit_parent=int(len(parent)>0),
                hit_child=int(len(child)>0),nested=int(pair),
                literals=int((nodes!=2).sum()),support='|'.join(
                    ''.join('*' if j==2 else str(j) for j in row) for row in nodes),
                weights=','.join('%.7g'%v for v in beta))


def threshold(x,rank):
    """Optional correction for a repeated centred simplex code, inferred from training spectra."""
    s = np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    if rank>=len(s)-1 or not np.allclose(s[rank:-1],s[rank],rtol=1e-7,atol=1e-8):
        return 0.
    tau = s[rank]/s[0]
    return tau if tau>.5 else 0.


def decode(values,tau=0.):
    return values>0 if not tau else (values-tau*np.sign(values))>0


def one(seed,scale,code,noise=0.,null=False):
    x,y,swaps,xt,eff = make(seed,scale,code,noise,null)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    _,p = deep.forward(x,net)
    _,test = deep.forward(xt,net)
    w = net[0][0]
    rows = []
    for mode in ['drive','one_white','one','one_input','paired','paired_input']:
        mat,mean,defect = factors(x,w,mode,seed,swaps[:2])
        train = (x-mean)@mat>0
        bits = (xt-mean)@mat>0
        for source in (['pred','labels','flat_cost','alias'] if mode=='one' else
                       ['pred','labels','flat_cost'] if mode=='paired' else ['pred']):
            if source=='alias':
                bits = decode((xt-mean)@mat,threshold(x,mat.shape[1]))
            rules,beta = fit(train,y if source=='labels' else p,source!='flat_cost')
            metrics = measure_rule(bits,rules,beta,eff)
            key = dict(seed=seed,scale=scale,code=code,noise=noise,null=int(null),
                       mode=mode,source=source,rank=mat.shape[1],defect=defect,
                       pretrain=np.mean((p-y)**2),original=deep.metrics(test,eff)['risk'])
            if null:
                # A permuted training target has no intended state rule.
                metrics['risk'] = np.mean(predict(bits,rules,beta)**2)
            rows.append(dict(**key,**metrics))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--first',type=int,default=10101)
    parser.add_argument('--seeds',type=int,default=8)
    parser.add_argument('--name',default='recover')
    parser.add_argument('--noise',type=float,default=0.)
    parser.add_argument('--null',action='store_true')
    args = parser.parse_args()
    rows = []
    for i in range(args.seeds):
        for code in ('simplex','dense'):
            for scale in (1,3,5,10,15):
                rows.extend(one(args.first+i,scale,code,args.noise,args.null))
        print(i+1,flush=True)
    write(args.name+'.tsv',rows)
