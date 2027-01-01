"""Plan six motor-pattern probes, then test known motor targeting on real six-coordinate endpoints."""
from pathlib import Path
import numpy as np, pandas as pd
import itertools,sys,zipfile
from inputs import save
from extract import check

def subset(screen,out):
    named=['DNa10','DNa15','DNb01','DNg02','DNp03','DNp20','DNp26']
    motors=[k+s for k in ['b1','b2','b3','i1','i2','tp1'] for s in 'LR']
    g=screen[screen.branch.isin(named)].groupby(['branch','somaSide'])[motors].sum()
    d=g.values.astype(float);norm=np.linalg.norm(d,axis=1)
    ix=norm>0;labels=np.array(['_'.join(a) for a in g.index])[ix];x=d[ix]/norm[ix,None]
    # Same perturbation strength after L2 normalisation. Does not model motor signs.
    rows=[]
    for threshold in (0,5,10):
        z=d[ix].copy();z[z<threshold]=0;z/=np.maximum(1,np.linalg.norm(z,axis=1,keepdims=True))
        options=np.array(list(itertools.combinations(range(len(z)),6)))
        sig=np.linalg.svd(z[options],compute_uv=False)
        best=int(np.argmax(sig[:,-1]));u=options[best]
        rows.append(dict(pruned_below=threshold,all_rank=int(np.linalg.matrix_rank(z)),tested=len(options),
                         full=int((sig[:,-1]>1e-8).sum()),singular_values=sig[best],panel=labels[u]))
    print(rows)
    best=rows[0]
    # Relative calibration on arbitrary six-dimensional readouts of this subspace, never a physical response.
    P=x[[list(labels).index(k) for k in best['panel']]]
    rng=np.random.default_rng(270650);mix=rng.normal(size=(96,6));v=mix@P
    fit=rng.normal(size=(12,6));score=(v@P.T@np.linalg.inv(P@P.T))@(P@fit)
    np.testing.assert_allclose(score,v@fit,atol=1e-10)
    save(out/'six_sites.json',dict(orders=motors,labels=labels,raw=d[ix],options=rows,
        max_span_error=np.max(abs(score-v@fit)),fit_rank=int(np.linalg.matrix_rank(P@fit))))
    # Prospective class matching by contact topology. Threshold fixed independently of identity.
    a=screen[screen.branch.isin(named)].copy()
    for axis in ['L','R']:
        p=a[a.somaSide==axis].groupby('branch')[motors].sum()
        assert set(p.index)==set(named)
    # Compare ipsilateral and contralateral channels in soma-centred coordinates.
    S=[]
    for side,other in [('L','R'),('R','L')]:
        cols=[m+s for m in ['b1','b2','b3','i1','i2','tp1'] for s in [side,other]]
        S.append(a[a.somaSide==side].groupby('branch')[cols].sum().loc[named].values)
    trials=[]
    for train,test in [(0,1),(1,0)]:
        for cut in [5,10,20,30]:
            tr=S[train]>=cut;te=S[test]>=cut
            def count(code):return len(np.unique(code,axis=0))
            valid=[]
            for k in range(1,7):
                for u in itertools.combinations(range(6),k):
                    idx=np.array([[2*j,2*j+1] for j in u]).ravel()
                    if count(tr[:,idx])<7:continue
                    code=(tr[:,None,idx]==te[None,:,idx]).all(axis=2)
                    valid.append(dict(panel=[motors[j*2][:-1] for j in u],hits=int(np.trace(code)),assigned=int(code.any(0).sum())))
                if valid:break
            trials.append(dict(train='LR'[train],threshold=cut,possible=count(tr),min_size=k if valid else None,panels=valid))
    save(out/'paired.json',dict(families=named,profiles=S,checks=trials));print(trials[:2])
def cross(folder,out):
    check(folder/'connectomics.zip','1d77943d8f6124bcdc1b1cc9e0d8154b')
    z=zipfile.ZipFile(folder/'connectomics.zip')
    def read(which):return pd.read_csv(z.open(next(f for f in z.namelist() if which+'/' in f and f.endswith('.csv'))))
    up=read('FAFB').groupby('pre_cell_type').weight.sum()
    down=read('MANC').groupby('type_post').weight.sum()
    res={k:int(up.get(k,0)) for k in ['LPT27','LPT49']}
    res.update({k:int(down.get(k+' MN',0)) for k in ['b1','b2','b3','i1','i2','tp1']})
    save(out/'replication.json',res);print(res)
def motor(out):
    # Cross-driver test. Estimate a bilateral b1 contrast from MB258C vs empty,
    # predict the SS04528 contrast. Keep dates intact and report all endpoints.
    d=pd.read_csv('../results/motor.csv.gz')
    axes=['X','Y','Z','roll','pitch','yaw']
    data=d[['v'+str(k) for k in range(32,38)]].values
    data[:,:3]-=30*d[['v0','v1','v2']].values
    q=d[['source','driver','session']].copy()
    q[axes]=data
    sess=q.groupby(['source','driver','session'])[axes].mean().reset_index()
    sess.to_csv(out/'motor_sessions.csv',index=False)
    assert len(sess)==23
    t=sess.groupby(['source','driver'])[axes].mean()
    rows=[]
    for label in ['activation','silencing']:
        sts=t.loc[label]
        for motor in ['MB258C','SS04528','b2-gal4']:
            rows.append([label,motor,*(sts.loc[motor]-sts.loc['SS01062']).values])
    df=pd.DataFrame(rows,columns=['source','driver']+axes);df.to_csv(out/'motor_deltas.csv',index=False)
    print(df.round(2).to_string(index=False))
    p=df[df.driver=='MB258C'][axes].values;v=df[df.driver=='SS04528'][axes].values
    save(out/'motor_test.json',dict(axes=axes,delta=p,hidden=v,improved=abs(p-v)<abs(v),sign=np.sign(p)==np.sign(v)))
if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    subset(pd.read_csv(out/'survey.csv'),out);cross(folder,out);motor(out)
