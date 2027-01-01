"""Post-hoc control for the distinction between search and execution."""
import json,sys
import numpy as np
from pathlib import Path
from sieve_wave import read,features,columns,fit_sc,ENDPOINTS,INTERVALS
from sieve_fit import score
from frontier import active
from tempfile import TemporaryDirectory

folder=Path(sys.argv[2])
with TemporaryDirectory() as tmp:
    x,days,split,_,ref=read(Path(sys.argv[1]),Path(tmp))
bank,_,_=features(x,split=='fit')
matches=0
for j,(gas,(_,unit)) in enumerate(ENDPOINTS.items()):
    y=ref[:,j]
    ix={s:(split==s)&np.isfinite(y) for s in INTERVALS}
    train=y[ix['fit']]
    for seed in [2719,3571,4513]:
        d=json.loads((folder/f'{gas}_{seed}_0.json').read_text())
        for name,z in [('raw',bank[0]),('full',columns(bank,63)),('zero',np.column_stack(
            (bank[0],np.zeros(len(x)))))]:
            p,m=fit_sc(z,ix['fit'],train,days//7,seed)
            s=score(y[ix['test']],p[ix['test']],unit,train.std(),np.quantile(train,.9))
            if name!='zero':
                assert d['0' if name=='raw' else '63']['model']==m
                assert d['0' if name=='raw' else '63']['test']==s
            else:
                print(gas,seed,'zero equals raw, Q, H, G',*[int(m==d[str(k)]['model']) for k in (0,1,2,16)],
                      'zero rmse',(s['sse']/s['n'])**.5)
                matches+=int(m==d['1']['model'])
print('zero equals Q',matches)
for bit in [1,2,4,8,16,32]:
    for mode in (['','radius','excess'] if bit==2 else ['']):
        outcomes=[]
        for f in sorted(folder.glob('*_0.json')):
            d=json.loads(f.read_text())
            for mask in range(64):
                if mask&bit: continue
                r=d[str(mask|bit)+mode]
                diff=[r[s]['sse']-d[str(mask)][s]['sse'] for s in ('screen','confirm','test')]
                outcomes.append([bool(active(r)&bit),diff[-1]<0,diff[-1]>0,max(diff)<0])
        a=np.array(outcomes)
        print(bit,mode,'used, wins, losses, wins all stages',a[a[:,0]].sum(0),
              'absent, wins, losses, wins all stages',len(a)-a[:,0].sum(),a[~a[:,0]].sum(0)[1:])
