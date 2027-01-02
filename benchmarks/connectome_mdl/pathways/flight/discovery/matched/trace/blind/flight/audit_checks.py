"""Summarise completed tests from public artefacts. This script never trains a predictor."""
import pandas as pd,numpy as np,hashlib,json,gzip,sys,itertools
from pathlib import Path
from inputs import save
def check(out):
    d=pd.read_csv(out/'candidates.csv.gz')
    assert len(d)==2400 and d.groupby('arm').size().eq(800).all()
    assert (d.weaker.ge(5).sum()==8 and d.weaker.ge(1).sum()==390)
    groups={}
    for k in [0,1,5]:
        x=d[d.weaker>=k]
        design=np.c_[pd.get_dummies(x.arm).values.astype(float),x.optogenetic_mid.astype(float),x.visual_pair.astype(float)]
        cols=np.unique(design,axis=0)
        groups[k]=dict(groups=len(cols),rank=int(np.linalg.matrix_rank(design)),paths=len(x),nullity=int(len(x)-np.linalg.matrix_rank(design)))
    v=pd.read_csv(out/'visual.csv');profiles={}
    for k,g in v.groupby('mode'):
        y=g[['dff','wing']].values
        p=g[['pred_dff','pred_wing']].values
        profiles[k]=dict(n=len(y),rmse=np.sqrt(((y-p)**2).mean(0)),max_abs_error=np.max(abs(y-p),axis=0),sign=(y*p>0).sum(0))
    s=json.loads((out/'six.json').read_text())
    t=pd.read_csv(out/'six_predictions.csv.gz')
    assert t.id.is_unique and len(t)==1152 and t.fast.sum()==118
    improvement={}
    for label,b in [('fast',t[t.fast]),('all',t)]:
        for j,a in enumerate(s['axes']):
            for name in s[label]['rmse']:
                d=b[name+'_'+a]-b['actual_'+a]
                if j>=3:d=(d+180)%360-180
                np.testing.assert_allclose(np.sqrt(np.mean(d*d)),s[label]['rmse'][name][j])
        improvement[label]={k:100*(1-np.square(np.array(s[label]['rmse']['joint'])/s[label]['rmse'][k])) for k in ['linear','own','rate']}
    print(groups)
    save(out/'verification.json',dict(observability=groups,visual=profiles,mse_gain=improvement))
if __name__=='__main__':check(Path(sys.argv[1]))
