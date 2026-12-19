"""Four hidden layers, all pairwise firing matrices and residual shortcuts."""
from concurrent.futures import ProcessPoolExecutor
import itertools
import numpy as np
from algebra import center,corr
from trial import task,pair_inputs
from run import write

WIDTH=32
PAIRS = tuple(itertools.combinations(range(4),2))


def start(seed,d):
    rng = np.random.default_rng(seed+701)
    sizes = [d]+[WIDTH]*4+[1]
    return [(rng.normal(size=(i,j))*np.sqrt((2 if j>1 else 1)/i),np.zeros(j))
            for i,j in zip(sizes,sizes[1:])]


def forward(x,model):
    layers = [x]
    for w,b in model[:-1]:
        layers.append(np.maximum(layers[-1]@w+b,0.))
    w,b = model[-1]
    return layers[1:],(layers[-1]@w+b).ravel()


def train(x,y,model,steps,lr):
    """Return fresh copies of requested checkpoints. No checkpoints chosen by test."""
    layers = [(w.copy(),b.copy()) for w,b in model]
    theta = [p for pair in layers for p in pair]
    m,s = [[np.zeros_like(p) for p in theta] for _ in range(2)]
    for step in range(max(steps)+1):
        if step in steps:
            yield step,[(w.copy(),b.copy()) for w,b in layers]
        if step==max(steps):
            break
        h,out = forward(x,layers)
        h = [x]+h
        err = (out-y)[:,None]/len(x)
        gradients = []
        for i in range(4,-1,-1):
            gradients.extend([err.sum(0),h[i].T@err])
            if i:
                err = (err@layers[i][0].T)*(h[i]>0)
        k=step+1
        for p,g,a,z in zip(theta,reversed(gradients),m,s):
            a[:] = .9*a+.1*g
            z[:] = .999*z+.001*g*g
            p -= lr*(a/(1-.9**k))/(np.sqrt(z/(1-.999**k))+1e-8)


def pair_stats(h):
    z = [center(a) for a in h]
    norms = [np.linalg.norm(a.T@a) for a in z]
    gate = []
    for a in h:
        u = center((a>0).astype(float))
        gate.append(u/np.maximum(np.linalg.norm(u,axis=0),1e-12))
    result = {}
    links = {}
    for i,j in PAIRS:
        name = str(i+1)+str(j+1)
        links[i,j] = gate[i].T@gate[j]
        result['cka'+name] = np.linalg.norm(z[i].T@z[j])**2/(norms[i]*norms[j])
        result['gate'+name] = links[i,j].max(1).mean()
    # For each source unit count if there is a path with r > .50 at every hop.
    paths = [np.eye(WIDTH,dtype=bool)]
    for i in range(3):
        paths.append(paths[-1]@(links[i,i+1]>.5))
    result['chain3'] = paths[2].any(1).mean()
    result['chain4'] = paths[3].any(1).mean()
    return result,links


def challenge(seed,scale):
    x,y,probe = task(seed,scale)
    swapped = pair_inputs(x,probe[1],seed)
    # These are new labelled counterexamples, using only training states.
    xx = np.vstack((x,swapped[0],swapped[1]))
    yy = np.tile(y,3)
    # The probe is the third, unused ID reassignment of the old states.
    # The final test uses unseen states, with eight independently permuted tag lists.
    rng = np.random.default_rng(2*seed)
    a,t,f = probe
    test = np.vstack([a+rng.permutation(t) for _ in range(8)])
    effects = np.tile(f,(8,1))
    return x,y,xx,yy,swapped[2],test,effects


def metrics(out,effects):
    coeff = np.linalg.lstsq(effects,out,rcond=None)[0]/[2.,-3.]
    return dict(risk=np.mean((out-effects@[2.,-3.])**2),
                parent=coeff[0],exception=coeff[1])


def ridge_residual(h,r,pen=.02):
    """Predict residual from one layer, with a dimensionless ridge penalty."""
    g = center(h)
    ell = pen*np.sum(g*g)/g.shape[1]
    coef = np.linalg.solve(g.T@g+ell*np.eye(g.shape[1]),g.T@center(r))
    return coef,r.mean()-h.mean(0)@coef


def one(job):
    scale,seed = job
    x,y,xx,yy,valid,xt,eff = challenge(seed,scale)
    traces,rows = [],[]
    for step,model in train(x,y,start(seed,x.shape[1]),(0,4,16,64,128),.004):
        h,out = forward(xx,model)
        stats,_ = pair_stats(h)
        traces.append(dict(scale=scale,seed=seed,step=step,
                           train=np.mean((out[:len(x)]-y)**2),
                           conflict=np.mean((out[len(x):]-yy[len(x):])**2),
                           **stats))
    hv,vpred = forward(valid,model)
    ht,testpred = forward(xt,model)
    r = yy-out
    for i in range(4):
        coeff,b = ridge_residual(h[i],r)
        valid_out = vpred+hv[i]@coeff+b
        result = testpred+ht[i]@coeff+b
        rows.append(dict(scale=scale,seed=seed,method='H'+str(i+1),
                         fit=np.mean((r-h[i]@coeff-b)**2),
                         validation=np.mean((valid_out-y)**2),**metrics(result,eff)))
    # Same new labels, same start, no new connections. Optimise all five maps.
    for step,net in train(xx,yy,model,(0,4,16,64,256),.002):
        rows.append(dict(scale=scale,seed=seed,method='adam'+str(step),
                         fit=np.mean((forward(xx,net)[1]-yy)**2),
                         validation=np.mean((forward(valid,net)[1]-y)**2),
                         **metrics(forward(xt,net)[1],eff)))
    return traces,rows


if __name__=='__main__':
    jobs = [(scale,seed) for scale in (1,3,5,10) for seed in range(9501,9521)]
    history,results = [],[]
    with ProcessPoolExecutor(4) as ex:
        for i,(a,b) in enumerate(ex.map(one,jobs),1):
            history.extend(a)
            results.extend(b)
            if i%10==0:
                print(i,len(jobs),flush=True)
    write('depth.tsv',history)
    write('reroute.tsv',results)
