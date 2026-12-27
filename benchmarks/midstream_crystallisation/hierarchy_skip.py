"""Independent transfer test for prediction-preserving insertion of a residual branch."""
import hierarchy as h
import numpy as np
import csv
from concurrent.futures import ProcessPoolExecutor

ARMS = ('linear','nonlinear','skip','insert','frozen_path','fixed_features')
M = len(ARMS)
INSERT = 316


def forward(x,state):
    l,b,q = state
    z = (x[:,None]@l).reshape(2,M,h.N,h.R)
    a = np.tanh(x[:,None]@b).reshape(2,M,h.N,h.H)
    factors = z+a@q
    return a,factors,factors[0]@factors[1].swapaxes(1,2)


def fit(data):
    x,mask,y,b0,q0 = data
    assert np.all(y[~mask]==0)
    w = mask/13.
    T = x[:,None].swapaxes(-2,-1)
    b = np.repeat(b0[:,None],M,axis=1)
    l = np.repeat((b0@q0)[:,None],M,axis=1)
    l[:,1] = 0.
    q = np.zeros((M,h.H,h.R))
    q[1] = q0
    reads = {}
    for t in range(h.READS[-1]+1):
        a,z,pred = forward(x,(l,b,q))
        if t==INSERT:
            for i in (3,4,5):
                np.testing.assert_array_equal(pred[i],pred[0])
                np.testing.assert_array_equal(q[i],0.)
        if t in h.READS:
            assert np.isfinite(pred).all()
            reads[t] = tuple(v.copy() for v in (l,b,q))
        if t==h.READS[-1]:
            break
        err = w*(y-pred)
        dz = np.stack([err@z[1],err.swapaxes(-2,-1)@z[0]])
        dq = (a.swapaxes(-1,-2)@dz).sum(0)-h.RIDGE*q
        da = (dz@q.swapaxes(-1,-2))*(1-a*a)
        db = T@da.reshape(b.shape[:3]+(h.B,h.H))-h.RIDGE*b
        dl = T@dz.reshape(l.shape[:3]+(h.B,h.R))-h.RIDGE*l
        dl[:,1] = 0.
        if t>=INSERT:
            dl[:,4] = 0.
        else:
            db[:,3:] = 0.
            dq[3:] = 0.
        dq[0] = 0.
        db[:,[0,5]] = 0.
        l += h.RATE*dl
        b += h.RATE*db
        q += h.HEAD_RATE*dq
    np.testing.assert_array_equal(l[:,4],reads[INSERT][0][:,0])
    np.testing.assert_array_equal(b[:,5],b0)
    return reads


def run(spec,masked=False):
    seed,scramble = spec
    data,(check,confirm),(test,truth,xnew,new) = h.world(seed,scramble,masked)
    reads = fit(data)
    rows = []
    for t,state in reads.items():
        old = forward(data[0],state)[-1]
        novel = forward(xnew,state)[-1]
        for i,arm in enumerate(ARMS):
            err = novel[i]-new
            def rmse(x):
                return np.sqrt(np.mean(x*x))
            metrics = (rmse((old[i]-data[2])[data[1]]),rmse((old[i]-confirm)[check]),
                       rmse((old[i]-truth)[test&~h.LOCAL]),rmse(err[~h.LOCAL]),rmse(err[h.LOCAL]),
                       rmse(err),(novel[i,~h.LOCAL]*new[~h.LOCAL]<0).mean(),
                       (abs(err)>1.6).mean(),np.maximum(abs(err)-1.6,0.).mean())
            rows.append([seed,t,arm,*[f'{v:.9g}' for v in metrics]])
    return rows


def check_baselines():
    with (h.OUT/'shared.tsv').open() as f:
        ref = {(r[1],r[2]):r[3:] for r in csv.reader(f,delimiter='\t') if r[0]=='90101'}
    for r in run((90101,False),True):
        if r[2] in ARMS[:2]:
            arm = 'linear_equal' if r[2]=='linear' else 'equal'
            np.testing.assert_allclose(np.array(r[3:],float),np.array(ref[str(r[1]),arm],float),atol=1e-7)
    print('Independent baseline check passed on 90101 for both models at every read',flush=True)


if __name__=='__main__':
    check_baselines()
    with ProcessPoolExecutor(3) as pool:
        for k,n in [('skip',16),('skip_scramble',8)]:
            with (h.OUT/(k+'.tsv')).open('w') as f:
                writer = csv.writer(f,delimiter='\t',lineterminator='\n')
                writer.writerow(h.FIELDS)
                for i,rows in enumerate(pool.map(run,[(s,k!='skip') for s in range(90401,90401+n)])):
                    if i==0:
                        assert rows==run((90401,k!='skip'),True)
                    writer.writerows(rows)
            print(k,n,'masked replay and insertion invariants passed',flush=True)
