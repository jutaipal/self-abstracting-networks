"""Preserve recorded responses, masks and the 279-node anatomical state."""
from pathlib import Path
import re,hashlib,json
import numpy as np
import pandas as pd
from atlas import load_atlas
from hierarchy import read,expand
from sources import load

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(raw):
    p=raw/'funatlas.h5'
    assert sha(p)=='53a99055667b853e1d3d6be573ec2613d38c9f6989f302ec38ecd38dd50c7975'
    labels,means,arr,q=load_atlas(p)
    ids=[re.sub(r'(?<![0-9])([1-9])$',r'0\1',v.decode()) for v in labels]
    wc=read(HERE/'../tour/stats/worm_selected.hier.json.gz')
    wg=read(HERE/'../tour/stats/gap_selected.hier.json.gz')
    chem,gap=expand(wc),expand(wg)
    names=wc['ids']
    assert names==wg['ids'] and len(set(ids)&set(names))==277
    assert set(names)-set(ids)=={'AWCL','AWCR'}
    for k,mat in [('worm',chem),('gap',gap)]:
        cells,x=load(raw.parent/'inputs',k)
        assert list(cells)==names
        np.testing.assert_array_equal(mat,x)
    # dFF[receiver, stimulated]. A missing measurement is never a zero.
    n=np.array([len(x) for x in arr.flat]).reshape(means.shape)
    m=np.array([np.mean(x) if len(x) else np.nan for x in arr.flat]).reshape(means.shape)
    np.testing.assert_allclose(m,means,rtol=1e-12,atol=1e-12,equal_nan=True)
    col={s:i for i,s in enumerate(names)}
    ix=np.array([col.get(s,-1) for s in ids])
    i,j=np.nonzero((n>=3)&(ix[:,None]>=0)&(ix[None,:]>=0)&np.isfinite(means)&~np.eye(len(ids),dtype=bool))
    y=np.array([np.median(arr[a,b]) for a,b in zip(i,j)])
    assert np.isfinite(y).all()
    t=pd.DataFrame(dict(source=ix[j],target=ix[i],stimulated=[ids[z] for z in j],recorded=[ids[z] for z in i],
                        trials=n[i,j],median=y,mean=means[i,j],q=q[i,j]))
    for k in ['stimulated','recorded']:
        t[k+'_group']=t[k].str.replace(r'[0-9]+$|[LR]$','',regex=True)
    summary=dict(total_values=int(n.sum()),finite_values=int(np.sum(np.isfinite(np.concatenate(list(arr.flat))))),
        aligned_ids=len(set(ids)&set(names)),all_measured_pairs=int(np.isfinite(means).sum()),
        retained_pairs=len(t),retained_trials=int(n[i,j].sum()),senders=int(t.stimulated.nunique()),
        classes=int(t.stimulated_group.nunique()),targets=int(t.recorded.nunique()))
    return t,summary,chem.astype(float),gap.astype(float),names

if __name__=='__main__':
    import sys
    raw=Path(sys.argv[1])
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
    t,s,*_=prepare(raw)
    print(s)
    (out/'worm_audit.json').write_text(json.dumps(s,indent=2)+'\n')
