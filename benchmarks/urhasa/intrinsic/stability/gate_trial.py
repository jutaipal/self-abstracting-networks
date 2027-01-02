from gates_data import datasets
from run import SANSession,SessionBudget,SymbolicASAWorker,Layer1,VIEWS,MissionSpec,Tier0Gatekeeper,rice
from san.hasa.urhasa.activation import Switch,contrasts,choose
from pathlib import Path
from dataclasses import replace
import numpy as np
import sys,json,time

def trial(x,y,parts,unit,seed,shift,anchor=False):
    tr,va,sc,cf,te=parts
    y=y.copy()
    if shift:
        for m in parts:y[m]=np.roll(y[m],m.sum()//2)
    start=time.process_time()
    bank=Layer1(x,tr)
    threshold=np.median(x[tr],axis=0)
    store=[]
    rows=[]
    def record(parent,word,pred):
        s,p,z,name=store[parent]
        rows.append(dict(parent=parent,view=name,word=word,base=s._model_bits(s.active_features)+rice(y[sc],pred,unit),
            screen=float(np.mean((pred-y[sc])**2)**.5)))
    for i,(name,t) in enumerate(VIEWS.items()):
        z=bank.evaluate(t)
        s=SANSession(z[tr],y[tr],z[va],y[va],seed=seed+i,val_groups=np.flatnonzero(va)//7,
            task='regression',budget=SessionBudget(max_total_candidates=4,max_rounds=1),
            strategy={'univariate_nl_corr_floor':0.})
        p=SymbolicASAWorker(s,rounds_per_dispatch=1,warm_start_max_features=8).run(
            z[tr],y[tr],z[sc],y[sc],z[cf],cycle_idx=1)
        assert p.n_candidates_searched==24
        store.append((s,p,z,name))
        record(i,'0',p.pred_screen)
        rows[-1]['terms']=[a.feature_id for a in s.active_features]
        if i==6:prefix=time.process_time()-start
    native=time.process_time()-start
    tick=time.process_time()
    # Rank parents on screen and terms by fit-only contribution variance.
    # Offer the same 8 columns exactly once, alternating available terms.
    slots=[]
    cache={}
    for i in sorted(range(7),key=lambda i:(rows[i]['base'],i)):
        s,p,z,_=store[i]
        if not s.active_features:continue
        cache[i]=contrasts(s,z[tr],z[sc])
        sd=contrasts(s,z[tr],z[tr]).std(0)
        slots.extend((i,int(j)) for j in np.argsort(-sd,kind='stable'))
    if slots:
        primary=next((slot for slot in slots if slot[0]==0),slots[0])
        for k in range(8):
            for policy in ['mute','low','high']:
                i,j=primary if anchor and policy!='mute' else slots[k%len(slots)]
                s,p,z,_=store[i]
                sw=Switch(j,k,policy)
                word=sw.encode(len(s.active_features))
                back=Switch.decode(word,len(s.active_features))
                pred=sw.apply(x[sc],threshold,p.pred_screen,cache[i][:,j])
                np.testing.assert_array_equal(pred,back.apply(x[sc],threshold,p.pred_screen,cache[i][:,j]))
                record(i,word,pred)
    gated=prefix+time.process_time()-tick
    # The last native worker (mixed) cannot inform the gate pool.
    ids=list(range(7))+list(range(8,len(rows)))
    plans={}
    for factor in [.95,1.,1.05,1.2]:
        e=factor*rows[0]['screen']
        for mode,pool in [('native',range(8)),('prefix',range(7)),('paid',ids),('free',ids),
                  ('mute',[i for i in ids if not rows[i]['word'].startswith('11')])]:
            plans[f'{factor}_{mode}']=choose(rows,pool,e,mode=='free')
    # Freeze all choices before any confirmation or test access.
    scale=float(y[tr].std())
    mission=MissionSpec('switch','screen term activation',primary_metric='mse',catastrophic_threshold=scale)
    for i in sorted({i for i in plans.values() if i is not None}):
        r=rows[i]
        s,p,z,_=store[r['parent']]
        sw=Switch.decode(r['word'],len(s.active_features))
        def adjust(mask,pred):
            if sw is None:return pred
            return sw.apply(x[mask],threshold,pred,contrasts(s,z[tr],z[mask])[:,sw.term])
        alt=replace(p,pred_screen=adjust(sc,p.pred_screen),pred_confirm=adjust(cf,p.pred_confirm),
                    struct_bits=p.struct_bits+len(r['word'])-1,n_candidates_searched=192)
        assert abs(r['screen']-np.mean((alt.pred_screen-y[sc])**2)**.5)<1e-9
        ev=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc]).evaluate_and_gate(alt,cycle_idx=1)
        err=adjust(te,p.predictor_fn(z[te]))-y[te]
        sig=np.maximum(p.sigma_fn(z[te]),1e-9)
        r.update(accepted=bool(ev.accepted),reasons=ev.rejection_reasons,confirm=ev.confirm_mse**.5,
            test=float(np.mean(err**2)**.5),mae=float(abs(err).mean()),cat=int((abs(err)>scale).sum()),
            q99=float(np.quantile(abs(err),.99)),coverage=float(np.mean(abs(err)<=1.96*sig)),
            nll=float(np.mean(.5*np.log(2*np.pi*sig**2)+.5*(err/sig)**2)))
    return dict(rows=rows,plans=plans,n=[int(m.sum()) for m in parts],threshold=threshold.tolist(),
        native_seconds=native,paid_seconds=gated,slots=len(slots),unique=len(set((r['parent'],r['word']) for r in rows[8:])))
if __name__=='__main__':
    out=Path(sys.argv[2])
    out.mkdir()
    for key,x,y,parts,u,cols,digest in datasets(sys.argv[1]):
        for seed,shift in [(24103,0),(25219,0),(26309,0),(24103,1)]:
            r=trial(x,y,parts,u,seed,shift)
            r.update(columns=cols,unit=u,digest=digest)
            name=f'{key}_{seed}_{shift}'
            (out/(name+'.json')).write_text(json.dumps(r,allow_nan=False)+'\n')
            print(name,r['slots'],r['unique'],flush=True)
