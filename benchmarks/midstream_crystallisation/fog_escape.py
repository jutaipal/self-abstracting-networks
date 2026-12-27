"""Can temporary expansion rescue a collapsed abstraction? CPU, no priors."""
import csv
import numpy as np
import plumber as p

FIRST, COUNT = 86101, 64
FORK, TRIAL, END = 562, 100, 1778
ARMS = ('gd','local','restart','refit','random_extra','plumber_extra','guard')
READS = (FORK, FORK+TRIAL, 1000, END)
FIELDS = 'seed condition step arm loss validation cross within wrong catastrophic excess mode accepted'.split()


def compress(u,v):
    a,s,b = np.linalg.svd(u@v.T,full_matrices=False)
    return a[:, :1]*np.sqrt(s[0]), b[:1].T*np.sqrt(s[0])


def edit(name,u,v,w,target,rng):
    u,v = u.copy(),v.copy()
    if name == 'restart':
        return (*[rng.normal(0,.12,u.shape) for _ in range(2)],'restart')
    if name == 'random_extra':
        return np.c_[u,rng.normal(0,.12,len(u))],np.c_[v,rng.normal(0,.12,len(v))],'random'
    if name == 'plumber_extra':
        u,v = np.c_[u,np.zeros(len(u))],np.c_[v,np.zeros(len(v))]
    method = 'alternate' if name=='refit' else 'plumber'
    _,_,mode,_ = p.visit(method,w,w*(target-u@v.T),u,v,rng)
    return u,v,mode


def exact():
    # Match the sign trap's penalty by rescaling the entire objective.
    c = p.L/(3/64)
    w = np.array([[1.,.25],[.25,1.]])*c
    y = np.ones((2,2))
    u = np.array([[.75],[-.75]])
    def loss(a,b):
        return .5*((w*(y-a@b.T)**2).sum()+p.L*((a*a).sum()+(b*b).sum()))/c
    a,b,m = edit('local',u,u,w,y,None)
    assert m=='none' and np.isclose(loss(a,b),875/1024)
    a,b,m = edit('plumber_extra',u,u,w,y,None)
    assert m=='neg'
    np.testing.assert_allclose(a@b.T,u@u.T+5/8)
    a,b = compress(a,b)
    np.testing.assert_allclose(a@b.T,5/8)
    assert loss(a,b)<loss(u,u)
    print('exact trap, compressed, optimum',loss(u,u),loss(a,b),471/5120)
    for _ in range(100):
        g = w*(y-a@b.T)
        a,b = a+.5*(g@b-p.L*a),b+.5*(g.T@a-p.L*b)
    np.testing.assert_allclose(loss(a,b),471/5120,atol=1e-12)
    a,b,m = edit('refit',u,u,w,y,None)
    print('direct refit loss',loss(a,b))


def world(seed,condition):
    rng,split,shuffle = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    n = 32
    def factor():
        return rng.choice([-1.,1.],n)*rng.uniform(.8,1.2,n)
    truth = np.outer(factor(),factor())
    inside = np.equal.outer(np.arange(n)//8,np.arange(n)//8)
    noise = rng.normal(0,.35,(n,n))
    order = np.empty((n,n),int)
    for i in range(0,n,8):
        for j in range(0,n,8):
            # Balanced per row and column in each block.
            order[i:i+8,j:j+8] = (split.permutation(8)[:,None]+split.permutation(8))%8
    counts = np.where(inside,6,1)
    train,check,test = order<counts,order==counts,order>counts
    assert np.all(train.astype(int)+check+test==1)
    assert [m.sum() for m in (train,check,test)]==[288,128,608]
    y = truth+noise
    if condition=='scramble':
        # No consistent relative signs between groups in the visible data.
        # Preserve within-group anchors, and rank one within each cross-block.
        flips = shuffle.choice([-1.,1.],(4,4))
        np.fill_diagonal(flips,1.)
        y[~test] *= flips.repeat(8,0).repeat(8,1)[~test]
    elif condition!='shared':
        raise ValueError(condition)
    w = train*np.where(inside,2.,1.)/15
    return w,check,test,inside,y,truth


def fit(seed,w,target,check,confirm):
    assert np.all(target[w==0]==0) and not np.any(check & (w>0))
    assert np.all(confirm[~check]==0)
    rng = np.random.default_rng([seed,731])
    u,v = [rng.normal(0,.12,(1,len(w),1)) for _ in range(2)]
    names,modes = ['gd'],['none']
    history = {}
    for t in range(END+1):
        if t==FORK:
            options = [(u[0],v[0],'none')]+[edit(k,u[0],v[0],w,target,rng) for k in ARMS[1:-1]]
            names,modes = ARMS[:-1],[z[2] for z in options]
            def stack(i):
                return np.stack([np.pad(z[i],((0,0),(0,2-z[i].shape[1]))) for z in options])
            u,v = stack(0),stack(1)
        if t==FORK+TRIAL:
            for j in (-2,-1):
                a,b = compress(u[j],v[j])
                u[j,:,:1],v[j,:,:1] = a,b
            u,v = u[:,:,:1].copy(),v[:,:,:1].copy()
            pred = u@v.transpose(0,2,1)
            mse = ((pred[:,check]-confirm[check])**2).mean(1)
            accepted = bool(mse[-1]<mse[0])
        pred = u@v.transpose(0,2,1)
        if t in (316,FORK,FORK+TRIAL,1000,END):
            loss = .5*((w*(pred-target)**2).sum((1,2))+p.L*((u*u+v*v).sum((1,2))))
            for j,name in enumerate(names):
                if t==FORK and j:
                    continue
                history[t,name] = pred[j].copy(),loss[j],modes[j],-1
            if t>=FORK+TRIAL:
                # Equal-age rollback, no further edits or adaptive selection.
                history[t,'guard'] = (*history[t,'plumber_extra' if accepted else 'gd'][:3],int(accepted))
        if t==END:
            break
        g = w*(target-pred)
        u,v = u+.18*(g@v-p.L*u),v+.18*(g.transpose(0,2,1)@u-p.L*v)
    assert u.shape[-1]==1 and np.isfinite(pred).all()
    return history


def run(seed,condition,mask=False):
    w,check,test,inside,y,truth = world(seed,condition)
    if mask:
        y[test] = np.nan
    history = fit(seed,w,np.where(w>0,y,0.),check,np.where(check,y,0.))
    rows = []
    for (t,name),(pred,loss,mode,accepted) in history.items():
        e = pred-truth
        cross = test & ~inside
        values = [loss,((pred[check]-y[check])**2).mean(),
                  *[np.sqrt((e[m]**2).mean()) for m in (cross,test&inside)],
                  (pred[cross]*truth[cross]<=0).mean(),(abs(e[test])>1.6).mean(),
                  np.maximum(abs(e[test])-1.6,0.).mean()]
        rows.append([seed,condition,t,name,*[f'{x:.10g}' for x in values],mode,accepted])
    return rows


if __name__=='__main__':
    exact()
    with open('fog_escape.tsv','w') as f:
        writer = csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(FIELDS)
        for condition in ('shared','scramble'):
            for seed in range(FIRST,FIRST+COUNT):
                rows = run(seed,condition)
                if seed==FIRST:
                    assert rows==run(seed,condition,True)
                writer.writerows(rows)
            print(condition,COUNT,'worlds, masked replay passed')
