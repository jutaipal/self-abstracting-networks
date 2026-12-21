"""Training-only actual DREAM evidence audit, no CNN fit or held-out labels."""
from run import features,catalog,split_data,torch,np,atomic_json
from evidence import crossfit
from pathlib import Path
from types import SimpleNamespace
import argparse
p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--ntrain',type=int,default=20000);p.add_argument('--device',default='cpu');a=p.parse_args()
torch.set_num_threads(4);d=np.load(a.parent/'scaled.npz');x,y=d['x'],d['y']
tr,*_=split_data(x,SimpleNamespace(ntrain=a.ntrain,cal_n=512,nval=5000))
_,_,s,b=catalog(a.parent,torch.device(a.device));X=features(torch.as_tensor(x[tr],device=a.device),b);Y=y[tr].astype(float);Y=(Y-Y.mean())/Y.std()
sg=s[:len(s)//2].cpu().numpy();rows=[]
for seed in (1729,9071,12011):
    rng=np.random.default_rng(seed+802);f=rng.permutation(np.arange(len(X))%3)
    e=crossfit(X,Y,f,sg);n=crossfit(X,rng.permutation(Y),f,sg)
    row=dict(seed=seed,actual=e,null=n,counts=[int(np.count_nonzero(v['weights'])) for v in e],null_counts=[int(np.count_nonzero(v['weights'])) for v in n])
    rows.append(row);print(seed,row['counts'],row['null_counts'],flush=True)
atomic_json(dict(ntrain=len(X),rows=rows),a.out)
