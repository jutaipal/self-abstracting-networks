"""Read the prior trained candidate matrices using independent probes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from joint import T,D,proj,trial
from conditional import discover
from scipy.stats import t

def centered(a):
    return a-a.mean(axis=0)
def corr(a,b):
    def unit(x):
        z=centered(x)
        return z/np.sqrt((z*z).sum(0)+1e-12)
    return unit(a).T@unit(b)

def gain(p,y,a=None):
    # Compare each source i as an addition to target j's own base a_j
    n=192
    x=p-p[:n].mean(0)
    y=y-y[:n].mean(0)
    h=np.zeros_like(y) if a is None else a-a[:n].mean(0)
    denom=(h[:n]*h[:n]).sum(0)+1e-9
    r=y-h*(h[:n]*y[:n]).sum(0)/denom
    k=x[:n].T@h[:n]/denom
    z=x[:,:,None]-h[:,None,:]*k
    b=(z[:n]*r[:n,None,:]).sum(0)/((z[:n]**2).sum(0)+1e-9)
    d=z[n:]*b
    return (2*d*r[n:,None,:]-d*d).mean(0)

def probe(seed,case):
    rec={}
    def learner(x,y,v,rv,method,order):
        bank,w=discover(x,y)
        rec['bank']=bank
        return bank[1],w
    def audit(method,u,beta,b):
        rec.update(u=u,beta=beta)
    list(trial(seed,case,audit=audit,methods=['capture'],learner=learner))
    # Group ids for reporting only, reconstructed from generator before any scores
    group=np.random.default_rng(seed).permutation(T)//4
    if case=='unrelated': group=np.arange(T)
    rng=np.random.default_rng([seed,4412])
    x=rng.normal(size=(1,704,D))
    noise=rng.normal(size=(704,T))
    if case in ['aligned','perm']:
        noise=np.sqrt(.6)*rng.normal(size=(704,1))+np.sqrt(.4)*noise
    u=rec['u']
    target=proj(x,(u*rec['beta'][:,None,:])@u.transpose(0,2,1)).T+noise
    g,p,l=[proj(x,rec['bank'][i]).T for i in [1,3,4]]
    # target is the nuisance-free task response plus fresh noise
    return group,dict(general_corr=corr(g,g),private_corr=corr(p,p),
        general_private_corr=corr(g,p),general_local_corr=corr(g,l),
        general_gain=gain(g,target),private_gain=gain(p,target),local_gain=gain(l,target),
        private_after_general=gain(p,target,g),local_after_general=gain(l,target,g),
        general_after_private=gain(g,target,p),general_after_local=gain(g,target,l))

def summarize(mat,group):
    same=group[:,None]==group
    for kind,mask in [('self',np.eye(T,dtype=bool)),('peer',same & ~np.eye(T,dtype=bool)),('outside',~same)]:
        if mask.any():yield kind,mat[mask].mean()

if __name__=='__main__':
    rows=[]; matrices={}
    for seed in range(33001,33017):
        for case in ['shared','aligned','unrelated','perm']:
            group,stats=probe(seed,case)
            for name,mat in stats.items():
                for kind,value in summarize(mat,group):
                    rows.append((seed,case,name,kind,value))
                order=np.argsort(group,kind='stable')
                matrices.setdefault((case,name),[]).append(mat[order][:,order])
        print(seed,flush=True)
    df=pd.DataFrame(rows,columns=['seed','case','matrix','edge','value'])
    df.to_csv('transfer.tsv',sep='\t',index=False,float_format='%.7g')
    wide=df.pivot(index=['case','matrix','seed'],columns='edge',values='value')
    wide['excess']=wide['self']-wide['peer']
    table=wide.groupby(['case','matrix']).mean()
    table['half95']=wide.groupby(['case','matrix']).excess.sem()*t.ppf(.975,15)
    table.to_csv('transfer_means.tsv',sep='\t',float_format='%.6g')
    tables=[]
    for (case,name),mats in matrices.items():
        a=pd.DataFrame(np.mean(mats,axis=0))
        a.insert(0,'matrix',case+'_'+name)
        tables.append(a)
    pd.concat(tables).to_csv('matrices.tsv',sep='\t',index=False,float_format='%.7g')
