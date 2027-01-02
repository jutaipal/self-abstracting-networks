"""Descriptive uncertainty on the independent 80 target columns, paired by target."""
import numpy as np,pandas as pd,json,sys
from pathlib import Path
from scipy import sparse as sp
from recover import matrix,factors,candidates,short,label
def run(work,scores,out):
    g=np.load(scores/'retrieval.npz');h=np.load(scores/'secondary.npz')
    info=json.loads((out/'walk.json').read_text())
    rng=np.random.default_rng(info['seed']);A=matrix(work/'masked.npz').tocsc();n=A.shape[0]
    groups=np.load(scores/'groups_masked.npz')
    chosen=np.r_[g['val'],g['test']]
    available=np.flatnonzero(~np.isin(groups['partition'],groups['keep'])&(np.diff(A.indptr)[groups['rows']]>=10))
    rng.permutation(available)
    i,j=A.nonzero()
    take=np.isin(j,chosen)&(rng.random(len(j))<.20)
    mask=sp.csc_matrix((np.ones(take.sum(),bool),(i[take],j[take])),shape=A.shape)
    Y=A.multiply(mask.maximum(mask.T)).tocsc()
    D=(A-Y).tocsc();m=factors(D);test=g['test']
    z=Y[:,test].tocsc()
    record=pd.DataFrame({'query':test,'held':np.diff(z.indptr)})
    for name in [info['term'],'FF']:
        term=next(t for t in candidates()[1] if label(t)==name)
        top=short(D,term,m,test)
        record[name]=[int(np.isin(v[:20],z.indices[z.indptr[q]:z.indptr[q+1]]).sum()) for q,v in enumerate(top)]
    assert record.held.sum()==info['ntest'] and record[info['term']].sum()==info['test'][0] and record.FF.sum()==info['forward'][0]
    record.to_csv(out/'target_counts.csv',index=False)
    rng=np.random.default_rng(270707);gain=(record[info['term']]-record.FF).to_numpy()
    indices=rng.integers(0,len(gain),(20000,len(gain)))
    boot=gain[indices].sum(1)/record.held.to_numpy()[indices].sum(1)
    signs=2*rng.integers(0,2,indices.shape)-1
    q=(1+int(((signs@gain)>=gain.sum()).sum()))/(len(signs)+1)
    # Count actual proposals at both levels, retaining multiplicity of different relays.
    first=g['top'][:,:20];second=h['top'][:,:20];r1=first[first>=0]
    assert np.array_equal(g['parents'],h['units'])
    mass=np.sum(second>=0,axis=1)[np.searchsorted(g['parents'],r1)]
    index=pd.Index(np.load(work/'lookup.npy'));ref=pd.read_csv(out/'links.csv')
    focus=index.get_indexer(ref.loc[ref.stage.eq(1),'post'].unique())
    focus_first=first[np.isin(g['outputs'],focus)];rr=focus_first[focus_first>=0]
    focus_mass=np.sum(second>=0,axis=1)[np.searchsorted(g['parents'],rr)]
    data=dict(seed=270707,draws=len(indices),winner=info['term'],paired_wins=int((gain>0).sum()),ties=int((gain==0).sum()),
           losses=int((gain<0).sum()),gain=float(gain.sum()/record.held.sum()),conditional_95=np.quantile(boot,[.025,.975]).tolist(),
           conditional_sign_tail=q,paths=int(mass.sum()),focus_paths=int(focus_mass.sum()),focus_senders=len(np.unique(rr)))
    (out/'checks.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(data)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
