"""Compare all frozen candidates, including negative controls."""
import csv
from pathlib import Path
import numpy as np
from signals import generate,extract
from fit import design
from evaluate import private_indices,score,compare

def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def replay(s,weights):
    X=design(s)
    p=s[:,0]
    out={k:p+X@b for k,b in weights.items()}
    out['parent_random']=s[:,2]
    np.testing.assert_allclose(out['sensitivity'],s[:,1],rtol=0,atol=1e-11)
    np.testing.assert_allclose(out['full'],p+s[:,14:].sum(1),rtol=0,atol=1e-11)
    return out

def main():
    a=np.load('stage.npy',mmap_mode='r')
    q=(a[:300000,51:101]>=100).mean(0)
    mask=(q>0)&(q<=.01)
    assert mask.sum()==13
    test=np.load('rep_test.npz')
    old=np.load('scaled.npz')
    y=test['y'].astype(float)
    n=len(y)
    x=np.vstack([test['x'],old['xt']])
    assert n==250000 and len(x)==321103
    z=extract(x)
    rare=(z[:n,51:101][:,mask]>=100).any(1)
    s=generate(x,z)
    out=replay(s,np.load('weights.npz'))
    assert all(np.isfinite(v).all() for v in out.values())
    idx=private_indices(Path('data'))
    rows=[]
    for name,p in out.items():
        r=score(old['yt'].astype(float),p[n:],idx)
        row=dict(model=name,mse=np.mean((y-p[:n])**2),r2=np.corrcoef(y,p[:n])[0,1]**2,
                 pearson_score=r['pearson_score'],spearman_score=r['spearman_score'])
        row.update({k+'_r2':v['pearson_r2'] for k,v in r['subsets'].items()})
        rows.append(row)
    write('scores.tsv',rows)
    rows=[]
    for subset,ix in [('all',np.ones(n,bool)),('rare',rare),('rest',~rare)]:
        for name in ['soft','joint_tree']:
            p=out[name][:n][ix]
            for ref,v in out.items():
                if ref==name: continue
                b=v[:n][ix]
                delta,low,high=compare(y[ix],p,b)
                rows.append(dict(subset=subset,n=ix.sum(),candidate=name,reference=ref,
                                 mse=np.mean((y[ix]-p)**2),ref_mse=np.mean((y[ix]-b)**2),
                                 delta=delta,low=low,high=high))
    write('comparisons.tsv',rows)
    np.savez('rep_challenge.npz',**{k:out[k][n:] for k in ['soft','joint_tree']})

if __name__=='__main__':
    main()
