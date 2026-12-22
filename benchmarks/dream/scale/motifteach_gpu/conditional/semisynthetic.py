"""Semi-synthetic labels from RC-collapsed motif scores; no sequence edits."""
import numpy as np


def inject(train, test, ytrain, ytest, prevalence, strength, seed=1729):
    train, test = np.asarray(train), np.asarray(test)
    p, b = np.asarray(prevalence), np.asarray(strength)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1] or p.shape != (train.shape[1],) or b.shape != p.shape:
        raise ValueError('incompatible shapes')
    if not (np.all((p > 0) & (p < 1)) and all(np.isfinite(x).all() for x in (train,test,p,b,ytrain,ytest))):
        raise ValueError('invalid inputs')
    if np.shape(ytrain) != (len(train),) or np.shape(ytest) != (len(test),):
        raise ValueError('label shape mismatch')
    threshold = np.quantile(train, 1-p, axis=0).diagonal()
    a, c = train > threshold, test > threshold
    if np.any(a.sum(0)==0):
        raise ValueError('empty feature: tied scores or insufficient sample size')
    sign = np.random.default_rng(seed).choice([-1,1], len(b))
    beta = b*sign*np.std(ytrain)
    return dict(train_mask=a,test_mask=c,threshold=threshold,beta=beta,
                train_delta=a@beta,test_delta=c@beta,
                train_y=ytrain+a@beta,test_y=ytest+c@beta)


def score(mask, beta, pred_delta):
    """Conditional joint OLS effect recovery; reject nonidentifiable designs."""
    X=np.column_stack((np.ones(len(mask)),mask))
    coef, _, rank, _ = np.linalg.lstsq(X,pred_delta,rcond=None)
    if rank != X.shape[1]: raise ValueError('rank deficient mechanism design')
    return dict(effect=coef[1:], error=coef[1:]-beta, count=mask.sum(0))


def selftest():
    rng=np.random.default_rng(19)
    x=rng.normal(size=(20000,4)); z=rng.normal(size=(10000,4))
    y=rng.normal(size=len(x)); v=rng.normal(size=len(z))
    args=(x,z,y,v,[.1,.01,.001,.01],[1,1,1,0])
    r=inject(*args); s=inject(*args)
    assert all(np.array_equal(r[k],s[k]) for k in r)
    assert np.array_equal(r['train_mask'].sum(0),[2000,200,20,200])
    q=score(r['test_mask'],r['beta'],r['test_delta'])
    np.testing.assert_allclose(q['error'],0,atol=1e-12)
    q0=score(r['test_mask'],r['beta'],np.zeros(len(z)))
    np.testing.assert_allclose(q0['effect'],0)
    print('counts',q['count'],'oracle max error',max(abs(q['error'])))


if __name__=='__main__': selftest()
