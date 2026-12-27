"""Toy mechanism presence diagnostic, independent seed pairs as sampling units."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from run import world, LR, RIDGE, N, SCALE

FIRST, CAL, TEST = 77101, 256, 512
RAW = Path('evidence.tsv')


def scores(seed, kind):
    y, train, check, test, _, _, bank, _, _, rng, _ = world(seed,512,kind)
    y[test] = np.nan
    a,b = np.zeros((2,N))
    u,v = [rng.normal(0,.12,(N,2)) for _ in range(2)]
    for t in range(179):
        f = a[:,None]+b+u@v.T
        g = np.where(train,y-f,0.)
        if t == 178:
            break
        g *= N/512
        a += LR*(g.sum(1)-RIDGE*a)
        b += LR*(g.sum(0)-RIDGE*b)
        du = g@v-RIDGE*u
        v += LR*(g.T@u-RIDGE*v)
        u += LR*du
    l,h = bank
    T = l[:,:,None]*h[:,None,:]
    dots = (T*g).sum((1,2))
    energy = (T*T*train).sum((1,2))
    var = np.mean(g[train]**2)
    rank = .5*(dots**2/(var*(energy+var/SCALE**4))-np.log1p(energy*SCALE**4/var))
    j = np.argmax(rank)
    r = (y-f)[check]
    def confirm(template):
        z = template[check]
        return (r@z)/(np.linalg.norm(z)*np.sqrt(np.mean(r*r)))
    p,_,q = np.linalg.svd(g)
    return confirm(np.sign(dots[j])*T[j]), rank[j], confirm(np.outer(p[:,0],q[0]))


def replay():
    for kind in ('weak','null'):
        with open('follow/'+kind+'512.tsv') as f:
            ref = {(int(r['seed']),r['arm']):int(r['pass']) for r in csv.DictReader(f,delimiter='\t')
                   if r['step']=='316'}
        for seed in range(73101,73125):
            x,_,z = scores(seed,kind)
            assert [x>0,x>2,z>2] == [ref[seed,a] for a in ('pull','gate','gate_svd')]


def generate():
    replay()
    with RAW.open('w') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['seed','weak','check','training','residual_svd'])
        for seed in range(FIRST,FIRST+CAL+TEST):
            for kind in ('null','weak'):
                w.writerow([seed,int(kind=='weak'),*('%.10g'%v for v in scores(seed,kind))])


def fit(x,y):
    m,s = x[:2*CAL].mean(0),x[:2*CAL].std(0)
    z = np.column_stack([np.ones(len(x)),(x-m)/s])
    a,b = z[:2*CAL],y[:2*CAL]
    def objective(w):
        t = a@w
        return (np.sum(np.logaddexp(0,t)-b*t)+.5*w[1:]@w[1:],
                a.T@(expit(t)-b)+np.r_[0.,w[1:]])
    res = minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
    if not res.success:
        raise ArithmeticError(res.message)
    return expit(z@res.x)


def report():
    data = np.loadtxt(RAW,skiprows=1)
    assert np.array_equal(data[:,0],np.repeat(np.arange(FIRST,FIRST+CAL+TEST),2))
    y,x = data[:,1],data[:,2:]
    assert np.array_equal(y,np.tile([0,1],CAL+TEST))
    probs = {}
    for name,bins in [('loose',(0,)),('strict',(2,)),('both',(0,2))]:
        levels = np.searchsorted(bins,x[:,0])
        def rate(k):
            mask = levels[:2*CAL]==k
            return (y[:2*CAL][mask].sum()+1)/(mask.sum()+2)
        probs[name] = np.array([rate(k) for k in range(len(bins)+1)])[levels]
    for name,cols in [('check',[0]),('training',[1]),('svd',[2]),
                      ('check_svd',[0,2]),('check_training',[0,1]),('all',[0,1,2])]:
        probs[name] = fit(x[:,cols],y)
    query = x[2*CAL:,0].reshape(TEST,2)
    for cut in [0,2]:
        print('threshold',cut,'false positives, true positives',*(query>cut).sum(0))
    losses = {}
    for name,p in probs.items():
        loss = -np.log2(np.clip(np.where(y,p,1-p),1e-15,1.))
        losses[name] = loss[2*CAL:].reshape(TEST,2).mean(1)
        print(name,'bits per case',round(losses[name].mean(),5))
    ix = np.random.default_rng(30923).integers(TEST,size=(5000,TEST))
    for a,b in [('loose','both'),('strict','both'),('both','check'),('check','check_svd'),
                ('check','check_training'),('training','check_training'),('check_training','all')]:
        d = losses[a]-losses[b]
        ci = np.quantile(d[ix].mean(1),[.025,.975])
        print(a,'to',b,'bits saved',*np.round([d.mean(),*ci],5))


if __name__ == '__main__':
    generate()
    report()
