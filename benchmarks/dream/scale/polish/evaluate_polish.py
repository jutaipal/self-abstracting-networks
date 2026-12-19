from pathlib import Path
import json,sys,csv
import numpy as np
from model import Model,prepare,shape,scan
from divergence import kl
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spectrum'))
from evaluate import score,private_indices

SLOW=['leash','free','spring','spring_drag','polish','polish_drag','kl_fixed','kl_adaptive']
FAST=['fast_'+k for k in ['leash','wide_tv','free','kl_wide','kl_wide_polish','kl_wide_drag']]
SEEDS=[1729,9071]

def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def rare_mask(m,x):
    d=json.loads(Path('dream_residual_leashed_model.json').read_text())
    p=np.vstack(d['pfm_effective'])
    t,_=prepare(np.load('scaled.npz')['x'][:300000])
    def hits(a):
        return np.vstack([scan(a[i:i+8192],m.off,p)[0]>=np.log(101) for i in range(0,len(a),8192)])
    freq=hits(t).mean(0)
    channels=(freq>0)&(freq<=.01)
    mask=hits(x)[:,channels].any(1)
    print('rare channels',channels.sum(),'rare rows',mask.sum(),flush=True)
    return mask

def compare(losses,rare):
    rows=[]
    for arms,seeds in [(SLOW,[1729]),(FAST,SEEDS)]:
        for first in arms:
            for ref in arms:
                if first==ref: continue
                for name,mask in [('all',np.ones(len(rare),bool)),('rare',rare)]:
                    d=np.mean([losses[first,s]-losses[ref,s] for s in seeds],axis=0)[mask]
                    h=1.96*d.std(ddof=1)/np.sqrt(len(d))
                    rows.append(dict(model=first,reference=ref,seeds=len(seeds),subset=name,n=len(d),
                                     delta_mse=d.mean(),low=d.mean()-h,high=d.mean()+h))
    return rows

def main():
    m=Model()
    test=np.load('confirm.npz')
    y=test['y'].astype(float)
    assert len(y)==75000
    data=np.load('scaled.npz')
    x,bg=prepare(np.vstack([test['x'],data['xt']]))
    rare=rare_mask(m,x[:len(y)])
    idx=private_indices(Path('data'))
    rows=[]; losses={}
    r=np.load('evidence.npz')['r']
    for name in SLOW+FAST+['fast_kl_constant']:
        for seed in (SEEDS if name in FAST else [1729]):
            key=f'{name}_{seed}'
            params=np.load(key+'.npz')
            a,d,fc=[params[k] for k in ('a','delta','fc')]
            method=name.removeprefix('fast_')
            cap=.2 if method=='wide_tv' else method!='free' and not method.startswith('kl_')
            p=m.anchor(a)
            e=shape(p,d,cap)[0]
            tv=.5*np.abs(e-p).sum(1)
            if cap: assert tv.max()<=(.2 if cap==.2 else .1)+1e-9
            if method.startswith('kl_'):
                bound={'kl_fixed':.01,'kl_adaptive':.001+.015*r**4,'kl_constant':.04}.get(method,.002+.05*r**4)
                assert np.all(kl(m,p,d)<=bound+1e-8)
            v=m.predict(x,bg,[a,d,fc],cap)
            v,vd=v[:len(y)],v[len(y):]
            loss=(v-y)**2
            losses[name,seed]=loss
            result=score(data['yt'].astype(float),vd,idx)
            row=dict(method=name,seed=seed,epoch=int(params['epoch']),mse=loss.mean(),
                     r2=np.corrcoef(v,y)[0,1]**2,rare_n=rare.sum(),rare_mse=loss[rare].mean(),
                     mean_tv=tv.mean(),max_tv=tv.max(),mean_kl=(e*np.log(e/p)).sum(1).mean(),
                     pearson_score=result['pearson_score'],spearman_score=result['spearman_score'])
            rows.append(row)
            print(key,row['mse'],row['pearson_score'],flush=True)
    write('scores.tsv',rows)
    write('paired.tsv',compare(losses,rare))
if __name__=='__main__':
    main()
