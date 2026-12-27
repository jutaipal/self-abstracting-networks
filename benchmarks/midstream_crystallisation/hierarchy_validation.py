"""Prospective comparison of two validation designs, 512 labels in either design."""
import csv
import numpy as np
import hierarchy as h


def refit(data):
    # Only the two equal-weight models at a single fixed endpoint.
    x,mask,y,b,q = data
    X = x.swapaxes(-1,-2)
    l = b@q
    for _ in range(1778):
        a = np.tanh(x@b).reshape(2,h.N,h.H)
        z = a@q
        g = mask*(y-z[0]@z[1].T)/13.
        dz = np.stack([g@z[1],g.T@z[0]])
        db = X@((dz@q.T)*(1-a*a)).reshape(2,h.K,h.B,h.H)
        dq = (a.swapaxes(-1,-2)@dz).sum(0)
        b = b+h.RATE*(db-h.RIDGE*b)
        q = q+h.HEAD_RATE*(dq-h.RIDGE*q)
        u,v = (x@l).reshape(2,h.N,h.R)
        g = mask*(y-u@v.T)/13.
        dl = X@np.stack([g@v,g.T@u]).reshape(2,h.K,h.B,h.R)
        l = l+h.RATE*(dl-h.RIDGE*l)
    def predict(inputs):
        a = np.tanh(inputs@b).reshape(2,h.N,h.H)
        u,v = a@q
        left,right = (inputs@l).reshape(2,h.N,h.R)
        return np.stack([left@right.T,u@v.T])
    return predict


def independent_validation(seed,x,check):
    # Recreate only the simulator's latent rule. A separate stream generates validation items.
    gen = np.random.default_rng(np.random.SeedSequence([seed,901]).spawn(5)[0])
    gen.normal(size=(2,h.K,2*h.B,h.D))
    rotation = np.linalg.qr(gen.normal(size=(2,h.K,h.D,h.D)))[0]
    rng = np.random.default_rng([seed,906])
    fresh = rng.normal(size=x.shape)
    fresh *= np.sqrt(h.D)/np.linalg.norm(fresh,axis=-1,keepdims=True)
    z = np.tanh(1.4*(fresh@rotation))
    u,v = ((z[...,::2]+z[...,1::2])/np.sqrt(2)).reshape(2,h.N,h.R)
    labels = ((u*[1.,.75])@v.T)[check]+rng.normal(0,.3,check.sum())
    return fresh,labels


def run(seed):
    train,(check,obs),report = h.world(seed,False,True)
    predict = refit(train)
    xval,labels = independent_validation(seed,train[0],check)
    assert check.sum()==len(labels)==512
    a = np.mean((predict(train[0])[:,check]-obs[check])**2,axis=1)
    b = np.mean((predict(xval)[:,check]-labels)**2,axis=1)
    decisions = int(a.argmin()),int(b.argmin())
    test,truth,newx,new = report
    assert np.unique(np.concatenate([train[0],xval,newx],axis=2).reshape(-1,h.D),axis=0).shape[0]==6*h.N
    old = np.sqrt(np.mean((predict(train[0])-truth)[:,test&~h.LOCAL]**2,axis=1))
    fresh = np.sqrt(np.mean((predict(newx)-new)[:,~h.LOCAL]**2,axis=1))
    return [seed,*a,*b,*decisions,*old,*fresh]


if __name__=='__main__':
    with (h.OUT/'shared.tsv').open() as f:
        ref = {r['arm']:r for r in csv.DictReader(f,delimiter='\t') if r['seed']=='90101' and r['step']=='1778'}
    values = run(90101)
    for j,k in enumerate(('linear_equal','equal')):
        np.testing.assert_allclose([np.sqrt(values[1+j]),values[7+j],values[9+j]],
                                   [float(ref[k][m]) for m in ('validation','familiar','new')],atol=1e-7)
    print('Both original models and confirmation errors replicated on excluded seed 90101')
    with (h.OUT/'validation.tsv').open('w') as g:
        out = csv.writer(g,delimiter='\t',lineterminator='\n')
        out.writerow('seed known_lin_mse known_net_mse new_lin_mse new_net_mse known_choice new_choice known_lin known_net new_lin new_net'.split())
        rows = []
        for s in range(90601,90625):
            row = run(s)
            out.writerow(row)
            rows.append(row)
    a = np.array(rows)
    choices = a[:,5:7].astype(int)
    print('nonlinear choices by known and new validation',choices.sum(0))
    ix = np.random.default_rng(90700).integers(len(a),size=(10000,len(a)))
    for k,err in [('familiar',a[:,7:9]),('new',a[:,9:11])]:
        selected = np.take_along_axis(err,choices,axis=1)
        d = selected[:,1]-selected[:,0]
        print(k,'fixed linear and nonlinear',err.mean(0),'chosen by known and new',selected.mean(0),
              'regret counts',(choices!=err.argmin(1)[:,None]).sum(0),
              'change',d.mean(),np.quantile(d[ix].mean(1),[.025,.975]))
