"""Diagnostics defined after primary results, kept separate from them."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from models import languages,predict,BETAS,COLUMNS,DOSE,TIME
from fit import read,compounds,plans,M,Z
from score import observed
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
coords,_=languages()
ids=compounds(20)
G=len(ids)
bootstrap=np.random.default_rng(2177).integers(0,G,(4000,G))
def ci(x):
    return list(np.quantile(x,[.025,.975]))

def paired(a,b):
    diff=np.sqrt(a[bootstrap].mean(1))-np.sqrt(b[bootstrap].mean(1))
    leave=np.sqrt((a.sum()-a)/(G-1))-np.sqrt((b.sum()-b)/(G-1))
    return [np.sqrt(a.mean()),np.sqrt(b.mean()),np.sqrt(a.mean())-np.sqrt(b.mean()),
            *ci(diff),int(sum(a<b)),leave.min(),leave.max()]

def shrink():
    scores=[]
    for bw,l in [(.85,.25),(.50,.25),(1.50,.25),(.85,.05),(.85,1.)]:
        coord={k:(v*.85/bw if k not in ['time','two'] else v) for k,v in coords.items()}
        coord['two']=np.column_stack([coord['dose'],coord['time']])
        groups={}
        for kind,hold,k,train,test in plans():
            for r in [1,2]:
                A=read(ids,r,96-hold if hold else 0,'log',train)
                target=observed(ids,r,96-hold if hold else 0,'log',test)
                P=predict(A,train,test,coord,ridge=l)
                factor=np.exp(-.5)
                if kind in ('time','joint'):
                    np.testing.assert_allclose(P['two'],factor*P['dose'],rtol=0,atol=1e-13)
                for tag,coef in [('ordinary',1.),('attenuated',factor)]:
                    errors=[np.mean((P[n]*coef-target)**2,axis=(1,2)) for n in ['unit','dose']]
                    for name in [kind]+([kind+'_'+str(hold)] if hold else []):
                        groups.setdefault((name,tag),[]).append(errors)
        for (name,tag),v in groups.items():
            scores.append([name,bw,l,tag,*paired(*np.mean(v,axis=0))])
    pd.DataFrame(scores,columns='task bandwidth ridge scale unit dose delta low high wins loo_min loo_max'.split()).to_csv(
        out/'sensitivity.tsv',sep='\t',index=False,float_format='%.10g')

def simulate():
    # Reuse the actual kernel prediction matrix by applying it to the identity.
    rng=np.random.default_rng(61235)
    rows=[]
    folds=np.random.default_rng(37193).permutation(G)%5
    for truth,kernel in [(0,'dose'),(1,'unit')]:
        x=coords[kernel]
        K=np.exp(-.5*np.sum((x[:,None]-x[None,:])**2,axis=-1))+.25*np.eye(8)
        L=np.linalg.cholesky(K)
        signal=rng.standard_normal((100,G,32,8))@L.T
        for held in range(4):
            train=np.flatnonzero(DOSE!=held)
            E=np.zeros((100,G,len(COLUMNS)))
            for d in sorted(set(DOSE[train])):
                t=train[DOSE[train]==d]; a=train[DOSE[train]!=d]
                P=predict(np.eye(len(a))[None,:,:],a,t,coords)
                for j,col in enumerate(COLUMNS):
                    diff=signal[...,a]@P[col][0].T-signal[...,t]
                    E[:,:,j]+=np.mean(diff**2,axis=(2,3))/3.
            for i in range(5):
                choice=E[:,folds==(i+1)%5,:].mean(axis=1).argmin(axis=1)
                rows.extend([truth,r,held,i,BETAS[c]] for r,c in enumerate(choice))
    a=pd.DataFrame(rows,columns=['truth','panel','held_index','fold','choice'])
    a.to_csv(out/'recovery.tsv',index=False,sep='\t')
    print(pd.crosstab(a.truth,a.choice))

def interaction():
    # Common panel chosen by the two time-matched rep1 control sets alone.
    v=[observed(ids,1,0,'log',np.arange(8)),read(ids,1,0,'log',np.arange(8))]
    v=[a.reshape(G,2,4,-1) for a in v]
    advance=[x[:,1]-x[:,0] for x in v]
    dx=[t-t.mean(axis=1,keepdims=True) for t in advance]
    # Dose increments at 24 hours versus waiting 48 h at the same starting dose.
    dd=[np.diff(t[:,0],axis=1) for t in v]
    dot=lambda a,b:(a*b).mean(axis=(1,2))
    along=(dot(advance[0][:,:3],dd[1])+dot(advance[1][:,:3],dd[0]))/2
    width=dot(*dd)
    I=dot(*dx)
    A=dot(*advance)
    assert np.all(M.all_umi==M.reported_umi)
    values=np.einsum('idg,ijg->idj',dx[0],dx[1])/dx[0].shape[-1]
    order=np.random.default_rng(9456).random((999,G,4)).argsort(-1)
    null=values[np.arange(G)[None,:,None],np.arange(4)[None,None,:],order].mean(axis=(1,2))
    np.savetxt(out/'interaction_null.txt',null,fmt='%.10g')
    pd.DataFrame(dict(id=ids,interaction=I,total=A,alignment=along,dose_power=width)).to_csv(
        out/'interaction.tsv',sep='\t',index=False,float_format='%.10g')
    def stats(x):
        return [float(x.mean()),*ci(x[bootstrap].mean(1)),int(sum(x>0))]
    summary=dict(interaction=stats(I),total=stats(A),alignment=stats(along),dose_power=stats(width),
                 p=float((1+sum(null>=I.mean()))/1000),median_null=float(np.median(null)))
    print(summary)
    (out/'interaction.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    shrink()
    simulate()
    interaction()
