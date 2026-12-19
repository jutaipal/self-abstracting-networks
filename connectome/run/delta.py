"""Sensitivity to graph definition. Select weights that changed most during dense training."""
from mine import *
changes=[]
for animal in ['worm','fly']:
    for j,level in enumerate(['early','higher']):
        mat,lab,side=circuit(animal,level)
        for seed in range(8101,8107):
            f=np.load('models/%s%d.npz'%(animal,seed))
            w0=f['initial'+str(j+1)]
            w=f[level]
            k=int((mat>0).sum())
            a=mask(w-w0,k)
            changes.append([animal,level,seed,(mask(w,k)&mask(w0,k)).sum()/k,(mask(w,k)&a).sum()/k])
            run(animal,level,'delta',seed,1,a,lab,side,'degree',29)
pd.DataFrame(changes,columns=['animal','level','seed','fraction_final_also_initial','fraction_final_also_delta']).to_csv('overlap.tsv',sep='\t',index=False)
