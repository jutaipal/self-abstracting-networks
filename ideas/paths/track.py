"""Independent trajectories, removing the diagonal of the example Gram as a control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import study
import deep
import mine
import complement as c
import levels
import numpy as np


def inputs(seed,task):
    x,y,xt,truth,events = study.data(seed, 'weak' if task=='independent' else task)
    if task=='independent':
        # Reproduce the latent states for this additional evaluator. No labels enter the miner.
        g = np.random.default_rng([seed,196])
        import itertools
        signs = np.array(list(itertools.product((-1.,1.),repeat=12)))
        def group(parity):
            rows = g.permutation(signs[signs.prod(axis=1)==parity])
            heads = np.unique(rows[:,:4],axis=0)
            a = g.permutation(np.vstack([rows[(rows[:,:4]==v).all(1)][:32] for v in heads]))
            return np.column_stack([(a[:,:2]>0).all(1),(a[:,4:8]>0).all(1)])
        training,events = group(1),group(-1)
        y = (training-[.25,.0625])@[2.,-3.]+np.random.default_rng(seed+900).normal(size=len(y))*.2
        truth = (events-[.25,.0625])@[2.,-3.]
    return x,y,xt,truth,events


def features(h, output):
    z = c.centre(h)
    f = c.centre(output)
    features = np.column_stack([f,c.centre(f*f)])
    raw = z.T@features
    q,r = np.linalg.qr(raw)
    if np.linalg.matrix_rank(raw) < 2:
        q = c.basis(raw)
        r = q.T@raw
        ordinary = z@q
        removed = ordinary - np.sum(z*z,axis=1,keepdims=True)*(features@np.linalg.pinv(r))
        return h.mean(0),q,ordinary,removed
    # Multiply by R inverse so ordinary and diagonal-removed coordinates use the same axes.
    coordinates = z@q
    no_self = coordinates - np.sum(z*z,axis=1,keepdims=True)*(features@np.linalg.inv(r))
    return h.mean(0),q,coordinates,no_self


def extract(h, output, hollow=False):
    mean,q,usual,removed = features(h,output)
    d,b,w = levels.gates(removed if hollow else usual,output,np.eye(q.shape[1]))
    return q@d,b+mean@q@d,w


def run(job):
    seed,task = job
    x,y,xt,truth,events = inputs(seed,task)
    rows = []
    times = study.STEPS if task in ('weak','strong') else (256,)
    for step,net in deep.train(x,y,deep.start(seed,x.shape[1]),times,.004):
        train = mine.trace(x,net)
        test = mine.trace(xt,net)
        def add(layer,name,out,bits=None):
            a,b = levels.matching(bits,events) if bits is not None else (np.nan,np.nan)
            rows.append(dict(seed=seed,task=task,step=step,layer=layer,method=name,
                             match_parent=a,match_exception=b,
                             gates=-1 if bits is None else bits.shape[1],
                             **c.metrics(out,test[2],truth,events)))
        add(4,'original',test[2])
        for layer in (0,2):
            h,ht = (x,xt) if layer==0 else (train[0][layer-1],test[0][layer-1])
            for mode in ('both','diagonal_removed'):
                rule = extract(h,train[2],mode=='diagonal_removed')
                add(layer,mode,*levels.predict(ht,rule))
            if layer==0 and step==256:
                add(0,'labels',*levels.predict(xt,extract(x,y)))
                add(0,'labels_removed',*levels.predict(xt,extract(x,y,True)))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    jobs=[(i,t) for i in range(19401,19417) for t in (*study.TASKS,'independent')]
    with ProcessPoolExecutor(args.workers) as pool:
        study.write('track.tsv',[r for group in pool.map(run,jobs) for r in group])
