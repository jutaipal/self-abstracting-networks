"""Cross-check the archive against predictions and quantify tail and paired errors."""
from pathlib import Path
import sys,json,hashlib,platform,gzip
from importlib.metadata import version
from collections import Counter
import numpy as np
import pandas as pd
from inputs import save,parts
from splits import make
AX=['X','Y','Z','roll','pitch','yaw']
def audit(root,dest):
    data,obs=parts(root/'motion')
    folds=make(obs)
    assert folds==json.loads((dest/'folds.json').read_text())
    df=pd.read_csv(dest/'autonomous.csv.gz')
    scores=df[df.horizon=='30'].set_index(['method','id']).sort_index()
    archived=np.load(dest/'autonomous.npz')
    errs=[]
    # Independent attitude check via the trace of the relative rotation.
    # The archive holds float32 positions and quaternions, the scorer uses float64.
    from scipy.spatial.transform import Rotation
    for k,kind,p,R in data:
        for name in ('full','constant','unguided','linear','shuffled'):
            w=archived[f'{k}_{name}']
            assert len(w)==len(p)-5 and np.isfinite(w).all()
            r=Rotation.from_quat(w[5,3:]).as_matrix()
            deg=np.degrees(np.arccos(np.clip((np.trace(R[10].T@r)-1)/2,-1,1)))
            dist=10*np.linalg.norm(p[10]-w[5,:3])
            ref=scores.loc[(name,k),AX].to_numpy(float)
            errs.append([abs(dist-np.sqrt(sum(ref[:3]))),abs(deg-np.sqrt(sum(ref[3:])))])
    mx=np.max(errs,axis=0)
    assert max(mx)<1e-4
    def magnitudes(t):
        return np.sqrt(t[AX].to_numpy().reshape(-1,2,3).sum(2))
    rng=np.random.default_rng(270506)
    results={}
    for kind in ['pooled','evasion','saccade']:
        block=scores if kind=='pooled' else scores[scores.kind==kind]
        models={name:magnitudes(t) for name,t in block.groupby(level=0)}
        base=models['full']
        n=len(base)
        draws=rng.multinomial(n,np.full(n,1/n),4000)
        report={}
        for name,v in models.items():
            delta=np.sqrt(draws@(base**2)/n)-np.sqrt(draws@(v**2)/n)
            exceed=v>[2,30]
            report[name]=dict(n=n,full_wins=(base<v).sum(0),rmse=np.sqrt((v*v).mean(0)),
                delta_ci_full_minus_this=np.quantile(delta,[.025,.975],axis=0),
                exceed_count=exceed.sum(0),either_count=int(exceed.any(1).sum()),
                mean_if_exceeded=[float(col[ex].mean()) if ex.any() else None for col,ex in zip(v.T,exceed.T)],
                median_q95_q99_max=np.quantile(v,[.5,.95,.99,1],axis=0))
        results[kind]=report
    book=json.load(gzip.open(dest/'increment_models.json.gz'))
    counts=Counter(repr(t) for f in book for t in f['models']['full']['terms'])
    digest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir()) if p.name!='audit.json' and p.is_file()}
    out=dict(date='2027-01-01',branch='urHASA-connectome-mdl',primary_commit='b4943fdca914bff9577eb2ba8d9c658793afa2b6',
        seed_partition=270501,seed_ports=270502,seed_counterexample=270503,seed_sign=270504,
        seed_axis=270505,seed_paired=270506,bootstrap_replicates=4000,
        units=['position mm','attitude degrees'],thresholds_exploratory=[2,30],max_archive_difference=mx,
        summary_30ms=results,term_folds=dict(counts.most_common()),sha256=digest,
        versions=dict(python=platform.python_version(),**{s:version(s) for s in ('numpy','scipy','pandas','pyarrow','openpyxl','reportlab')}))
    save(dest/'audit.json',out)
    for name in ['full','unguided','constant']:
        print(name,results['pooled'][name])
    print(mx,counts.most_common(6))
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
