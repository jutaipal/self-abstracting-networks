from gate_trial import *
from shared_data import sources
from san.hasa.urhasa.shared_gate import Group,cluster,select

def compare(x,y,parts,unit,groups,seed,shift):
    tr,va,sc,cf,te=parts
    y=y.copy()
    if shift:
        for m in parts:y[m]=np.roll(y[m],m.sum()//2)
    start=time.process_time()
    bank=Layer1(x,tr)
    threshold=np.median(x[tr],axis=0)
    store=[]
    rows=[]
    def record(parent,word,pred,kind,count):
        s,p,z,name=store[parent]
        rows.append(dict(parent=parent,view=name,word=word,kind=kind,count=count,
            base=s._model_bits(s.active_features)+rice(y[sc],pred,unit),
            screen=float(np.mean((pred-y[sc])**2)**.5)))
    for i,(name,t) in enumerate(VIEWS.items()):
        z=bank.evaluate(t)
        vg=groups[va]
        if len(np.unique(vg))==1:vg=np.arange(len(vg))
        s=SANSession(z[tr],y[tr],z[va],y[va],seed=seed+i,val_groups=vg,
            task='regression',budget=SessionBudget(max_total_candidates=4,max_rounds=1),
            strategy={'univariate_nl_corr_floor':0.})
        p=SymbolicASAWorker(s,rounds_per_dispatch=1,warm_start_max_features=8).run(
            z[tr],y[tr],z[sc],y[sc],z[cf],cycle_idx=1)
        assert p.n_candidates_searched==24
        store.append((s,p,z,name))
        record(i,'0',p.pred_screen,'native',0)
        rows[-1]['terms']=[a.feature_id for a in s.active_features]
        if i==6:prefix=time.process_time()-start
    times={'native':time.process_time()-start}
    pools={'native':list(range(8)),'prefix':list(range(7))}
    for kind in ['individual','shared','whole']:
        tick=time.process_time()
        slots=[]
        cache={}
        for i in sorted(range(7),key=lambda i:(rows[i]['base'],i)):
            s,p,z,_=store[i]
            if not s.active_features:continue
            train=contrasts(s,z[tr],z[tr])
            cache[i]=(train,contrasts(s,z[tr],z[sc]))
            slots.extend((i,int(j)) for j in np.argsort(-train.std(0),kind='stable'))
        if kind!='individual':slots=[(i,j) for i,j in slots if len(store[i][0].active_features)>=2]
        pool=list(range(7))
        if slots:
            for k in range(8):
                i,j=slots[k%len(slots)]
                s,p,z,name=store[i]
                train,test=cache[i]
                n=train.shape[1]
                mask=cluster(train,j) if kind=='shared' else (1<<n)-1
                for policy in ['mute','low','high']:
                    obj=Switch(j,k,policy) if kind=='individual' else Group(mask,k,policy)
                    w=obj.encode(n)
                    op=type(obj).decode(w,n)
                    pred=op.apply(x[sc],threshold,p.pred_screen,test[:,j] if kind=='individual' else test)
                    pool.append(len(rows))
                    record(i,w,pred,kind,1 if kind=='individual' else mask.bit_count())
        pools[kind]=pool
        times[kind]=prefix+time.process_time()-tick
    pools['repeat']=pools['shared']
    pools['nomute']=[i for i in pools['shared'] if not rows[i]['word'].startswith('10')]
    plans={}
    for factor in [.95,1.,1.05,1.2]:
        for mode,ids in pools.items():
            plans[f'{factor}_{mode}']=select(rows,ids,factor*rows[0]['screen'],mode)
    scale=float(y[tr].std())
    mission=MissionSpec('subgraph','switch branches',primary_metric='mse',catastrophic_threshold=scale)
    for i in sorted({i for i in plans.values() if i is not None}):
        r=rows[i]
        s,p,z,_=store[r['parent']]
        op=(Switch if r['kind']=='individual' else Group).decode(r['word'],len(s.active_features))
        def adjust(m,pred):
            if op is None:return pred
            terms=contrasts(s,z[tr],z[m])
            return op.apply(x[m],threshold,pred,terms[:,op.term] if isinstance(op,Switch) else terms)
        ps=adjust(sc,p.pred_screen)
        assert abs(r['screen']-np.mean((ps-y[sc])**2)**.5)<1e-9
        alt=replace(p,pred_screen=ps,pred_confirm=adjust(cf,p.pred_confirm),
                    struct_bits=p.struct_bits+len(r['word'])-1,n_candidates_searched=192)
        ev=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc]).evaluate_and_gate(alt,cycle_idx=1)
        err=adjust(te,p.predictor_fn(z[te]))-y[te]
        sig=np.maximum(p.sigma_fn(z[te]),1e-9)
        r.update(accepted=bool(ev.accepted),reasons=ev.rejection_reasons,confirm=ev.confirm_mse**.5,
            test=float(np.mean(err**2)**.5),mae=float(abs(err).mean()),cat=int((abs(err)>scale).sum()),
            q99=float(np.quantile(abs(err),.99)),coverage=float(np.mean(abs(err)<=1.96*sig)),
            nll=float(np.mean(.5*np.log(2*np.pi*sig**2)+.5*(err/sig)**2)))
    return dict(rows=rows,plans=plans,times=times,n=[int(m.sum()) for m in parts],
                threshold=threshold.tolist(),pools=pools)

if __name__=='__main__':
    out=Path(sys.argv[2])
    out.mkdir()
    for name,(x,y,parts,u,g),cols,h in sources(sys.argv[1]):
        for seed,shift in [(40111,0),(41213,0),(42323,0),(40111,1)]:
            r=compare(x,y,parts,u,g,seed,shift)
            r.update(digest=h,columns=cols,unit=u)
            key=f'{name}_{seed}_{shift}'
            (out/(key+'.json')).write_text(json.dumps(r,allow_nan=False)+'\n')
            print(key,[len(r['pools'][k]) for k in ('individual','shared')],flush=True)
