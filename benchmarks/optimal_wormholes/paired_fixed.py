"""Post hoc control. Keep solver randomness fixed during actual withdrawals."""
from pathlib import Path
import sys
from statistics import median
import numpy as np
from paired_run import SEEDS,ENDPOINTS,upstream,Layer1,ROOT,hourly,evaluate,loss,rice
from paired_search import probes,plans
from paired_audit import wtl,save

def run(path,out):
    x,parts,f,day=upstream.load(path)
    clean=Layer1(x.copy(),parts[0])
    trials=[]
    for gas,(_,u) in ENDPOINTS.items():
        y=f[gas+'(GT)'].to_numpy(float)
        ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
        for seed in SEEDS:
            case=False,y,ix,day,seed,u
            methods={}
            for arm in ('portfolio','sieve'):
                bank=Layer1(x,parts[0])
                rows,private=[],[]
                def ask(m,slot):
                    p,word=hourly(bank,m,y,ix,day,seed)
                    sc=ix[2]
                    row=dict(gas=gas,seed=seed,arm=arm,mask=m,slot=slot,model=len(word),
                        n=p.n_candidates_searched,rmse=loss(y[sc],p.pred_screen),
                        rice=rice(y[sc],p.pred_screen,u))
                    rows.append(row)
                    private.append((bank.evaluate(ROOT[m]),p,word,None))
                    return row
                probes(arm,ask)
                assert len(rows)==8 and sum(r['n'] for r in rows)<=352
                methods[arm]=rows,private,plans(arm,rows,False)
            for arm,(rows,private,chosen) in methods.items():
                for i,(r,obj) in enumerate(zip(rows,private,strict=True)):
                    evaluate(clean,case,r,obj)
                    r['reasons']='|'.join(r['reasons'])
                    r['selected']=','.join(k for k,v in chosen.items() if v==i)
                    trials.append(r)
            for a in methods['portfolio'][0]:
                for b in methods['sieve'][0]:
                    if a['mask']==b['mask']:assert a['program']==b['program']
            print(gas,seed,flush=True)
    save(out,trials)
    groups={k:[r for r in trials if k in r['selected'].split(',')]
            for k in ('portfolio','small','sieve','raw','full')}
    for k,g in groups.items():
        assert len(g)==9
        print(k,'vs portfolio',wtl(g,groups['portfolio']),'vs raw',wtl(g,groups['raw']),
              'vs full',wtl(g,groups['full']),'accepted',sum(r['accepted'] for r in g),
              'big',sum(r['big'] for r in g),'median',*[round(median(
                  r['test'] for r in g if r['gas']==s),4) for s in ENDPOINTS])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
