"""Permute training and validation jointly, leaving the test fold intact."""
from directions import *
from itertools import islice
rows=[]
for seed in (27101,27102,27103):
    x,y,_,_=yeast(sys.argv[1],seed)
    for i in range(20):
        yp=y.copy()
        yp[:2700]=np.random.default_rng([seed,i]).permutation(yp[:2700])
        fit=list(islice(run('null',seed,2300,(x,yp,None,None),False),8))[-1]
        assert fit['method']=='revise'
        rows.append(dict(fit,perm=1,index=i))
pd.DataFrame(rows).to_csv('null.tsv',sep='\t',index=False)
