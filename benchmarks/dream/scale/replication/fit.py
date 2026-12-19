"""Fit every correction from the five independent calibration blocks."""
import csv
import numpy as np
from blocks import tree,replicate

N=100000
WIDTH=125
TAIL=slice(14,65)

def design(s):
    p,t,_,d,u=s[:,:5].T
    m=s[:,5:]
    return np.column_stack([np.ones(len(s)),p-11,t-p,u,(d-1)*u,m,(d-1)[:,None]*m])

def family(only_tail=False,gate=True,seed=None):
    rng=np.random.default_rng(seed)
    cols=[]; groups=[]
    if not only_tail:
        cols.extend(np.eye(WIDTH)[:5])
        groups.extend(['base']*5)
    sub=[('tail',14,51)] if only_tail else [('head',5,9),('tail',14,51)]
    if gate and not only_tail:
        sub.extend([('slope_head',65,9),('slope_tail',74,51)])
    pieces=[]
    for name,start,n in sub:
        B,depth=tree(n,None if seed is None else rng.permutation(n))
        for v,k in zip(B.T,depth):
            col=np.zeros(WIDTH)
            col[start:start+n]=v
            pieces.append((k,name,col))
    for k,name,col in sorted(pieces,key=lambda a:a[0]):
        cols.append(col)
        groups.append(f'{name}_{k}')
    return np.column_stack(cols),groups

def least_squares(G,h,T):
    return T@np.linalg.solve(T.T@G@T,T.T@h)

def tsv(path,columns,rows):
    with open(path,'w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(columns.split())
        w.writerows(rows)

def fit(s,y):
    assert s.shape==(6*N,65) and y.shape==(6*N,)
    X=design(s[:N])
    pilot=X.T@X/N
    grams=[]; moments=[]; rows=[]
    for k in range(1,6):
        ix=slice(N*k,N*(k+1))
        X=design(s[ix])
        r=y[ix]-s[ix,0]
        grams.append(X.T@X/N)
        moments.append(X.T@r/N)
        t=X[:,TAIL].sum(1)
        b=t@r/(t@t)
        rows.append([k,t@r/N,t@t/N,b,np.mean((r-b*t)**2-r*r)])
    G=np.mean(grams,axis=0)
    H=np.array(moments)
    h=H.mean(0)
    I=np.eye(WIDTH)
    out={'rank9':np.zeros(WIDTH),'full':I[:,TAIL].sum(1),'sensitivity':I[:,2]}
    t=out['full']
    alpha=np.clip(t@h/(t@G@t),0,1)
    out['soft']=alpha*t
    rows.append(['pooled',t@h,t@G@t,alpha,alpha**2*(t@G@t)-2*alpha*(t@h)])
    tsv('folds.tsv','fold alignment energy multiplier within_fit_delta',rows)
    out['tail_ols']=least_squares(G,h,I[:,TAIL])
    out['blend']=least_squares(G,h,I[:,:5])
    T,groups=family()
    out['roots']=least_squares(G,h,T[:,:9])
    out['full_ols']=least_squares(G,h,I)
    log=[]
    def add(name,T,groups):
        out[name],info=replicate(pilot,H,T,groups)
        log.extend([[name,*row] for row in info])
    add('tail_tree',*family(only_tail=True))
    add('ungated_tree',*family(gate=False))
    add('joint_tree',T,groups)
    add('flat',T,['all']*WIDTH)
    add('by_coordinate',T,list(map(str,range(WIDTH))))
    for seed in range(8):
        add('shuffle_'+str(seed),*family(seed=seed))
    out['shuffle_mean']=np.mean([out[f'shuffle_{i}'] for i in range(8)],0)
    tsv('reliability.tsv','model group size cross_energy mean_noise squared_mean weight',log)
    for name,b in out.items():
        assert b.shape==(WIDTH,) and np.isfinite(b).all(),name
    return out

if __name__=='__main__':
    s=np.load('rep_fit_signals.npy',mmap_mode='r')
    y=np.load('rep_fit.npz')['y'].astype(float)
    np.savez_compressed('weights.npz',**fit(s,y))
