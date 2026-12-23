"""Post hoc direction alignment and reproducibility audit. Eigenvectors for scoring only."""
from directions import *
from scipy.optimize import linear_sum_assignment
from itertools import islice

def audit(seed,n,perm=False,rotate=False):
    data=synth(seed,n)
    x,y,(u,b),clean=data
    if rotate:
        q=np.linalg.qr(np.random.default_rng(55).normal(size=(64,64)))[0]
        x=x@q
        u=q.T@u
    rows=[]
    def inspect(name,m):
        eig,v=np.linalg.eigh(m)
        top=np.argsort(-abs(eig))[:4]
        cos=(u.T@v[:,top])**2
        i,j=linear_sum_assignment(-cos)
        c=cos[i,j]
        rows.append(dict(seed=seed,n=n,perm=int(perm),method=name,cos2=c.mean(),
            strong=c[:2].mean(),weak=c[2:].mean(),aligned=(c>.5).sum(),
            signed=((c>.5)&(b*eig[top[j]]>0)).sum()))
    results=list(islice(run('fresh',seed,n,(x,y,(u,b),clean),perm,inspect),8))
    return pd.DataFrame(rows),pd.DataFrame(results).drop(columns='ms')
if __name__=='__main__':
    a,s=audit(24001,768)
    pd.testing.assert_frame_equal(s,audit(24001,768)[1],check_exact=True)
    _,rot=audit(24001,768,rotate=True)
    inv=s.method!='diag'
    pd.testing.assert_frame_equal(s[inv],rot[inv],atol=1e-9,rtol=1e-9)
    print('Repeat and rotation checks passed')
    data=pd.concat([audit(seed,n,p)[0] for seed in range(24001,24017) for n in [768,2300] for p in [0,1]])
    data.to_csv('angles.tsv',sep='\t',index=False,float_format='%.8g')
    data.groupby(['n','perm','method']).mean().drop(columns='seed').to_csv('angles_means.tsv',sep='\t',float_format='%.5g')
