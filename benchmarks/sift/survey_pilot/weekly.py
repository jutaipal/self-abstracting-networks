"""Post-hoc seasonal challenges for both half-hourly leads."""
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inputs import load
from learn import encode,fit_eq,inputs,parameter_bytes,predict,series,split

def compare(panel,cache,name):
    with zipfile.ZipFile(panel) as z:
        row=next(r for r in json.loads(z.read('corpus.json'))['entries'] if
            r['id']==name and r['arm']=='off' and r['h']==1)
    train=load(cache/(name+'.train'))
    full=load(cache/(name+'.full'))
    x,ok=series(full)
    assert ok.all()
    _,i,_,depth=split(train,1)
    idx=np.arange(len(train['values']),len(x))
    assert len(idx)==row['n'] and depth>=337
    results={}
    def record(rule,pred,size):
        error=x[idx]-pred
        results[rule]=dict(rmse=float(np.sqrt(np.mean(error**2))/full['scale']),
                           code_bits=8*(len(encode(error))+size))
    record('last_week',x[idx-336],0)
    record('last_week_change',x[idx-1]+x[idx-336]-x[idx-337],0)
    lagsets={'weekly_ridge':[1,335,336,337],
             'two_seasons':[1,2,47,48,49,335,336,337]}
    for key,lags in lagsets.items():
        model=fit_eq(inputs(x,i,1,lags),x[i]-x[i-1],lags)
        record(key,predict(model,x,idx,1),parameter_bytes(model))
    record('blind_sift',predict(row['model'],x,idx,1),parameter_bytes(row['model']))
    assert results['blind_sift']['rmse']==row['rmse']['sift']
    assert results['blind_sift']['code_bits']==row['encoded_bits']['sift']
    return dict(n=len(idx),original_gain_pct=row['gain'],original_net_bits=row['saved_bits'],
                original_reference=row['reference'],original_rmse=row['rmse'],comparisons=results)

if __name__=='__main__':
    root,cache=map(Path,sys.argv[1:])
    tests=[('forecast_taylor','00001'),('nab_nyc_taxi','00003')]
    print(json.dumps({k:compare(root/'panels'/(i+'.zip'),cache/i,k)
                      for k,i in tests},indent=2))
