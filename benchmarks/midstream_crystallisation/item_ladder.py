"""Independent items by labels per item. Build item_fit.so first, see ITEMS.md."""
import ctypes as ct
import csv
from pathlib import Path
import itertools
import numpy as np
import hierarchy as h
import hierarchy_validation as hv

FIRST, COUNT = 91201, 16
SIZES = (8,16,32)
OUT = Path('items')
STEPS = (100,316,562,1000,1778)
ARMS = ('linear','hierarchy')
HEADER = 'seed control items degree labels step arm val_known val_new familiar new within_new all_new sign_error catastrophic excess'.split()
assert (h.K,h.B,h.D,h.H,h.R)==(8,8,4,6,2)
advance = ct.CDLL(str(Path(__file__).with_name('item_fit.so').resolve())).advance
ds = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
ints = np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
advance.argtypes = [ds,ds,ints,ints,ds]+[ct.c_int]*3+[ct.c_double]*3
advance.restype = None


def fit(x,i,j,y,bottom,head,steps=STEPS):
    b = x.shape[2]
    assert b in SIZES and x.shape==(2,8,b,4)
    assert bottom.shape==(2,8,4,6) and head.shape==(6,2)
    assert i.shape==j.shape==y.shape==(len(y),) and len(y)>0
    assert 0<=min(i.min(),j.min()) and max(i.max(),j.max())<8*b
    pad = np.zeros((2,256,4))
    pad[:,:8*b] = x.reshape(2,8*b,4)
    state = np.concatenate([z.ravel() for z in (bottom,head,bottom@head)])
    params = [state,pad,np.ascontiguousarray(i,np.int32),np.ascontiguousarray(j,np.int32),
              np.ascontiguousarray(y,np.float64),b,len(y)]
    snapshots = {}
    last = 0
    for t in steps:
        assert t>last
        advance(*params,t-last,h.RATE,h.HEAD_RATE,h.RIDGE)
        assert np.isfinite(state).all()
        snapshots[t] = state.copy()
        last = t
    return snapshots


def predict(x,state):
    w = state[:384].reshape(2,8,4,6)
    q = state[384:396].reshape(6,2)
    l = state[396:].reshape(2,8,4,2)
    def pair(z):
        u,v = z.reshape(2,-1,2)
        return u@v.T
    return np.stack([pair(x@l),pair(np.tanh(x@w)@q)])


def design(seed,control=False):
    (old,_,_,bottom,head),(check,observed),(test,familiar,newx,new) = h.world(seed,False,True)
    valx,vy = hv.independent_validation(seed,old,check)
    # Reuse the old descriptor stream, rotations, normalised inputs and held-out samples.
    gen,split,_,_,flip = map(np.random.default_rng,np.random.SeedSequence([seed,901]).spawn(5))
    gen.normal(size=(2,8,16,4))
    rotation = np.linalg.qr(gen.normal(size=(2,8,4,4)))[0]
    extra,noise,links = map(np.random.default_rng,np.random.SeedSequence([seed,912]).spawn(3))
    x = extra.normal(size=(2,8,32,4))
    x *= 2/np.linalg.norm(x,axis=-1,keepdims=True)
    x[:,:,:8] = old
    assert np.unique(np.concatenate([x,valx,newx],2).reshape(-1,4),axis=0).shape[0]==768
    latent = np.tanh(1.4*(x@rotation))
    latent = (latent[...,::2]+latent[...,1::2])/np.sqrt(2)
    u,v = latent[:,:,:8].reshape(2,64,2)
    np.testing.assert_allclose((u*[1.,.75])@v.T,familiar,atol=1e-12)
    sign = flip.choice([-1.,1.],(8,8)) if control else np.ones((8,8))
    np.fill_diagonal(sign,1.)
    signs = sign.repeat(8,0).repeat(8,1)
    order = np.empty((8,8,8,8),int)
    for a,c in itertools.product(range(8),repeat=2):
        order[a,:,c,:] = (split.permutation(8)[:,None]+split.permutation(8))%8
    # Fixed validation matching from the original experiment. Reserve slot 7 for test.
    base = order.reshape(64,64)
    assert np.array_equal(check,base==np.where(h.LOCAL,6,1))
    known = base==7
    assert known.sum()==check.sum()==512 and np.all(test[known])
    check_set = (old,valx,check,observed[check]*signs[check],vy*signs[check])
    evaluation = (old,known&~h.LOCAL,familiar,newx,new)
    # Each slot is a perfect matching within a context pair. Skip slot 1 across contexts.
    slots = np.where(np.eye(8,dtype=bool)[:,None,:],np.arange(4)[None,:,None],
                     np.array([0,2,3,4])[None,:,None]).transpose(0,2,1)
    eps = noise.normal(0,.3,(8,32,8,32))
    datasets = {}
    for b in SIZES:
        chunks = b//8
        edges = []
        for k in range(4):
            blocks = []
            for a,c in itertools.product(range(8),repeat=2):
                row,col = np.where(order[a,:,c,:]==slots[a,c,k])
                perm = links.permutation(chunks)
                rr = (row[None,:]+8*np.arange(chunks)[:,None]).ravel()
                cc = (col[None,:]+8*perm[:,None]).ravel()
                assert not np.any((check|known)[a*8+rr%8,c*8+cc%8])
                blocks.append(np.stack([a*b+rr,c*b+cc]))
            edges.append(np.hstack(blocks))
        for d in SIZES:
            i,j = np.hstack(edges[:d//8])
            assert np.all(np.bincount(i)==d) and np.all(np.bincount(j)==d)
            assert len(set(zip(i,j)))==8*b*d
            a,r,c,s = i//b,i%b,j//b,j%b
            truth = (latent[0,a,r]*[1.,.75]*latent[1,c,s]).sum(1)
            y = (truth+eps[a,r,c,s])*sign[a,c]
            datasets[b,d] = (x[:,:,:b],i,j,y,bottom,head)
    return datasets,check_set,evaluation


def run(seed,control=False):
    data,checks,tests = design(seed,control)
    rows = []
    for (b,d),args in data.items():
        if control and b*d!=256:
            continue
        snapshots = fit(*args)
        old,valx,check,oy,vy = checks
        # Save validation scores for both models before reading test targets.
        val = {}
        for t,z in snapshots.items():
            val[t] = [((predict(x,z)[:,check]-y)**2).mean(1) for x,y in [(old,oy),(valx,vy)]]
        x,m,truth,xnew,new = tests
        for t,z in snapshots.items():
            fresh = predict(xnew,z)
            err = fresh-new
            def rmse(delta,mask):
                return np.sqrt((delta[:,mask]**2).mean(1))
            metrics = [*val[t],rmse(predict(x,z)-truth,m),rmse(err,~h.LOCAL),rmse(err,h.LOCAL),
                       np.sqrt((err*err).mean((1,2))),(fresh[:,~h.LOCAL]*new[~h.LOCAL]<0).mean(1),
                       (abs(err)>1.6).mean((1,2)),np.maximum(abs(err)-1.6,0.).mean((1,2))]
            for idx,arm in enumerate(ARMS):
                rows.append([seed,int(control),b,d,len(args[3]),t,arm,*[f'{v[idx]:.10g}' for v in metrics]])
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for control,n in [(False,COUNT),(True,COUNT//2)]:
        with (OUT/('scramble.tsv' if control else 'raw.tsv')).open('w') as f:
            out = csv.writer(f,delimiter='\t',lineterminator='\n')
            out.writerow(HEADER)
            for seed in range(FIRST,FIRST+n):
                out.writerows(run(seed,control))
                f.flush()
                print(seed,control,flush=True)
