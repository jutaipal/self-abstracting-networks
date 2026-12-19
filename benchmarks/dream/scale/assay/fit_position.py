"""Additional test on the stronger archived positional model. Its biological
weights never change; only the same postprocessing functions are fitted."""
from pathlib import Path
import json,subprocess
import numpy as np
from scipy.special import ndtr
from scipy.optimize import least_squares
from prepare_assay import key
from dream_scale_data import sample
from replay import predict

d=np.load('scaled.npz')
xf,_,s,_=sample(['data/validation-00000-of-00001.parquet'],0,1729)
seen={key(z) for z in np.r_[d['seq'],d['seqt']]}
previous=[i for i in np.random.default_rng(9067).permutation(len(s)) if key(s[i]) not in seen][:50000]
seen.update(map(key,s[previous]))
fresh=[i for i in np.random.default_rng(9068).permutation(len(s)) if key(s[i]) not in seen][:50000]
assert len(fresh)==50000
X=np.vstack([d['x'][300000:],d['xt'],xf[fresh]])
y=np.load('fit_y.npy'); yv=y[300000:]; ym=float(y[:300000].mean());ys=float(y[:300000].std())
subprocess.run(['g++','-O3','-march=native','-fopenmp','-shared','-fPIC','predict.cpp','-o','predict.so'],check=True)
p=predict(X,json.loads(Path('dream_position_results.fixed.json').read_text()))
N=len(yv)
q=ndtr((p-ym)/ys)
b=np.linalg.lstsq(np.c_[np.ones(N),q[:N]],yv,rcond=None)[0]
assert b[1]>0
def f(v,x):return v[0]+v[1]*ndtr((x-v[2])/v[3])
r=least_squares(lambda v:f(v,p[:N])-yv,[0,20,ym,ys],bounds=([-50,0,ym-4*ys,.1*ys],[50,100,ym+4*ys,20*ys]),max_nfev=60)
preds=dict(positional_frozen=p,positional_fixed_cdf=b[0]+b[1]*q,positional_fit_cdf=f(r.x,p))
np.savez('position_predictions.npz',**preds)
sv=yv==np.rint(yv)
stats={k:dict(val_mse=float(np.mean((v[:N]-yv)**2)),val_high_quality_mse=float(np.mean((v[:N][~sv]-yv[~sv])**2))) for k,v in preds.items()}
Path('position_fit.json').write_text(json.dumps({'fit':stats,'fixed_affine':b.tolist(),'fitted_cdf':r.x.tolist(),'training_center':ym,'training_scale':ys,'fitted_success':bool(r.success)},indent=2)+'\n')
print(stats,flush=True)
