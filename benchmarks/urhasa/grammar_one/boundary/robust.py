"""Worst-case one-pulse guarantees. The mask is allowed to persist to a chosen width."""
import numpy as np
from fit import save
from .identify import OUT,read,earlier,pulse_space,origins
from .instrument import decode,replay,pack
from .budget import panel_values


def choose(codes,panels):
    weights=np.array(earlier('deletions')['weights'])
    cube=pulse_space(codes)
    v=panel_values(cube,panels)
    x,y=np.array([(codes.index(a),codes.index(b)) for b in codes for a in origins(codes,b)[1:]]).T
    order=sorted(range(len(panels)),key=lambda i:(panels[i]['outputs'],panels[i]['inputs'],i))
    models={}
    for limit in range(1,5):
        # A distinguishing count is guaranteed only when all allowed
        # continuations have different outcomes from the clean model.
        good=(v[:,x]!=v[:,y]) & (np.array([s['inputs'] for s in panels])[:,None]>limit)
        for width in (2,3,4):
            for ports in range(1,5):
                js=np.array([j for j in order if panels[j]['inputs']<=width
                             and panels[j]['outputs']<=ports])
                fixed=int(js[good[js].sum(1).argmax()])
                row=dict(fixed=fixed,guaranteed=int(good[fixed].sum()))
                for name,p in [('off',np.ones(len(x))),('on',weights[x])]:
                    gain=(good[js]*p)@np.eye(len(codes))[y]
                    best=js[gain.round(14).argmax(0)]
                    available=gain.max(0)>0
                    row[name]=np.where(available,best,-1).tolist()
                    row[name+'_guaranteed']=int(good[best[y],np.arange(len(y))].sum())
                models[f'{limit}_{width}_{ports}']=row
    return models,v


def run():
    panels=read('panels')['records']
    codes=earlier('model')['tables']
    models,v=choose(codes,panels)
    save(OUT/'robust_plans.json',models)
    summary={}
    with np.load(OUT/'integers.npz') as t:
        a,b=t['challenges'].T
        fault=a!=b
        for seed,r in read('fits').items():
            if seed=='88101':
                continue
            source=decode(r,t[seed+'_raw'])
            obs={}
            for j in range(1,5):
                cube=source[replay(t['codes'],a,b,j),np.arange(16)]
                ids=np.searchsorted(codes,pack(cube))
                obs[j]=panel_values(cube,panels)!=v[:,ids]
            for k,plan in models.items():
                top=int(k[0])
                row={}
                for arm in ('fixed','off','on'):
                    index=np.full(len(a),plan[arm]) if arm=='fixed' else np.array(plan[arm])[ids]
                    hits=np.array([(index>=0)&obs[j][index,np.arange(len(a))]
                                   for j in range(1,top+1)])
                    assert not hits[:,~fault].any()
                    proven=int(hits.all(0).sum())
                    assert proven==plan['guaranteed' if arm=='fixed' else arm+'_guaranteed']
                    num=[panels[u]['outputs'] if u>=0 else 0 for u in index]
                    row[arm]=dict(detected=proven,sensors=sum(num),worst=max(num))
                if k in summary:
                    assert row==summary[k]
                else:
                    summary[k]=row
            # Preserve entire panels. Shuffle which original instrument is
            # paired to the current system, within each baseline pattern.
            if seed=='88102':
                strata=((t['codes'][:,None]>>(5*np.arange(4)))&1)@(1<<np.arange(4))
                rng=np.random.default_rng(88181)
                assignment=np.tile(np.arange(len(strata)),(1000,1))
                for z in np.unique(strata):
                    local=np.flatnonzero(strata==z)
                    assignment[1:,local]=local[np.argsort(rng.random((999,len(local))),axis=1)]
                q=next(i for i,p in enumerate(panels) if p['pulse']==7 and p['read']==11)
                values=panel_values(source,panels)[q]
                flags=values[assignment[:,np.searchsorted(codes,a)]]!=v[q,ids]
                tp,fp=flags[:,fault].sum(1),flags[:,~fault].sum(1)
                assert tp[0]==144 and fp[0]==0
                null=dict(tp=tp.tolist(),fp=fp.tolist(),p=float(np.mean((tp==144)&(fp==0))),
                          mean_tp=float(tp[1:].mean()),mean_fp=float(fp[1:].mean()))
    for name in ('1_3_3','2_3_3','3_4_3','4_4_4'):
        print(name,summary[name])
    print('null',null['p'],null['mean_tp'],null['mean_fp'])
    save(OUT/'robust_check.json',dict(score=summary,permutations=null))


if __name__=='__main__':
    run()
