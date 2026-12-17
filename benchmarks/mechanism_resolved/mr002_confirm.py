import json,sys
import numpy as np
from scipy.stats import t
from mr002_revision import data,grow,evaluate

def confirm(X,y,bank,alpha=.05):
    # Bank proposed using first 4500; next 1500 independent for confirmation.
    H=X[4500:6000,bank].toarray().astype(float); H=np.column_stack([np.ones(len(H)),H]); z=y[4500:6000]
    inv=np.linalg.pinv(H.T@H); b=inv@H.T@z; df=len(z)-np.linalg.matrix_rank(H); s2=np.sum((z-H@b)**2)/df
    p=2*t.sf(np.abs(b[1:])/np.sqrt(np.maximum(np.diag(inv)[1:]*s2,1e-15)),df)
    # Holm (relative to selected bank; omitted features may bias coefficients).
    order=np.argsort(p); keep=[]
    for j,i in enumerate(order):
        if p[i]>alpha/(len(p)-j):break
        keep.append(bank[i])
    return keep
if __name__=='__main__':
    for seed in map(int,sys.argv[1:]):
        ids,beta,X,t0,y,A,B,d=data(seed); bank=grow(X[:4500],y[:4500],64,16); o={}
        for alpha in [.05,.2]:
            b=confirm(X,y,bank,alpha);o['confirm_'+str(alpha)]=evaluate(X,t0,y,A,B,d,ids,beta,b)
        # Validation-selected nested budgets, all candidates learned from discovery only.
        from sklearn.linear_model import Ridge
        bs=[bank[:k] for k in (32,40,44,48,56,64)]; choices=[]
        for b in bs:
            for a in (1,5,20,80):
                f=Ridge(alpha=a).fit(X[:6000,b].toarray(),y[:6000]); choices.append((np.mean((f.predict(X[6000:7500,b].toarray())-y[6000:7500])**2),len(b)))
        k=min(choices)[1];o['adaptive_budget']=evaluate(X,t0,y,A,B,d,ids,beta,bank[:k]);o['adaptive_budget']['chosen_budget']=k
        open(f'confirm_{seed}.json','w').write(json.dumps(o)); print(seed,[(m,v['iid'],v['active'],len(v['bank'])) for m,v in o.items()],flush=True)
