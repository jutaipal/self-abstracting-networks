"""Post hoc scale selection. See AMPLITUDE.md for the frozen follow-up."""
from decide import (np, pd, sys, json, Path, Study, train, local_basis, NAMES,
                    correction, bundle, decide, controls, inv)
from scipy import sparse as sp

def panels(s):
    assert s.strict==0
    mats=[]; means=[]
    for name,depth in zip(s.names,s.depth):
        folder=s.p/name
        X=sp.csr_matrix(tuple(np.load(folder/(key+'.npy'),mmap_mode='r')
                    for key in ('data','indices','indptr')),shape=(len(depth),s.n+57001))
        avg=X.sqrt().astype(float).T@(1/np.sqrt(depth)/len(depth))
        means.append(np.r_[avg[:s.n,0],avg[s.n:-1,1]])
        mats.append(X)
    folds=[]
    for k in range(3):
        tr=np.delete(np.array([0,3,5]),k)
        v=np.var(np.stack(means)[tr],axis=0)
        ids=np.stack([np.argsort(-v[:s.n],kind='stable')[:256],
                      s.n+np.argsort(-v[s.n:],kind='stable')[:256]])
        _,old=s.panels('gate'+str(k),tr)
        np.testing.assert_array_equal(old,ids[:,:128])
        assert np.unique(ids).size==512 and v[ids].min()>0
        folds.append(ids[:,128:])
    U=np.unique(folds)
    counts=[X[:,U].toarray() for X in mats]
    for k,new in enumerate(folds):
        tr=np.delete(np.array([0,3,5]),k)
        _,te=s.split(k)
        screen,conf=[np.setdiff1d(np.flatnonzero(s.days==d),tr) for d in sorted(s.days[tr])]
        np.testing.assert_array_equal(np.sort(np.r_[tr,screen,conf,te]),np.arange(7))
        X,old=s.panels('gate'+str(k),tr)
        yield k,0,tr,screen,conf,te,old,s.centred(tr,X)
        X=[tuple(np.sqrt(A[:,np.searchsorted(U,new[m])]/dep[:,m,None]) for m in (0,1))
           for A,dep in zip(counts,s.depth)]
        yield k,1,tr,screen,conf,te,new,s.centred(tr,X)

def residual(R,j,m,w,B,F):
    x,y=R[j][m],R[j][1-m]
    b=x@B
    d=correction(w,b,x@F)
    e=y-b
    return b,d,e,float(np.sum(e*d)/np.sum(d*d)) if np.any(d) else 0.

def choose(s,workers,gain,floor,threshold,dest):
    term,_=local_basis()
    log=[]; raw={}
    for k,p,tr,sc,cc,te,ids,R in panels(s):
        for m,w in enumerate(workers):
            kappas=[]
            for i,j in (tr,tr[::-1]):
                B,F=s.maps(np.array([i]),R,m)
                kappas.append(residual(R,j,m,w,B,F)[3])
            a=float(np.clip(min(kappas),0,1))
            B,F=s.maps(tr,R,m)
            S=bundle(s,R,sc,m,B,F,w)
            C=bundle(s,R,cc,m,B,F,w)
            S.d*=a; C.d*=a
            eligible=bool(w.sc.base_injection_accepted_)
            seed=7700+2*k+m+100*p
            tag=f'panel{p}_{k}_{m}'
            info,raw[tag]=decide(S,C,eligible,gain,term,floor,threshold,seed)
            null={}
            for u,key in enumerate(['paired','centred']):
                null[key],arr=controls(S,C,eligible,gain,term,floor,threshold,seed+10000*(u+1),key)
                raw.update({tag+'_'+key+'_'+n:v for n,v in arr.items()})
            log.append(dict(tag=tag,day=s.times[k],m=m,direction=NAMES[m],panel=p,
                         ids=ids.tolist(),kappas=kappas,alpha=a,null=null,**info))
    (dest/'scale.json').write_text(json.dumps(log,indent=1,allow_nan=False)+'\n')
    np.savez_compressed(dest/'scale_null.npz',**raw)

def score(s,workers,dest,ref):
    log={z['tag']:z for z in json.loads((dest/'scale.json').read_text())}
    first=pd.read_csv(ref/'results/libraries.tsv',sep='\t')
    rows=[]
    for k,p,tr,_,_,te,ids,R in panels(s):
        for m,w in enumerate(workers):
            r=log[f'panel{p}_{k}_{m}']
            assert ids.tolist()==r['ids']
            B,F=s.maps(tr,R,m)
            a=r['alpha']
            applied=a if r['choice']['local'] else 0.
            for i in te:
                b,d,e,k_test=residual(R,i,m,w,B,F)
                y=R[i][1-m]
                mse=np.mean(e**2)
                def gain(t):
                    q=1-np.mean((e-t*d)**2)/mse
                    np.testing.assert_allclose(q,t*(2*k_test-t)*np.mean(d**2)/mse,atol=1e-12)
                    return q
                if p==0:
                    z=first[(first.tag==f'primary_{k}_{m}')&(first.library==s.names[i])&(first.model=='sc')]
                    np.testing.assert_allclose(gain(1.),z.gain.item(),atol=1e-10)
                new=e-applied*d
                rows.append(dict(tag=r['tag'],panel=p,day=s.times[k],direction=NAMES[m],
                    library=s.names[i],k_ab=r['kappas'][0],k_ba=r['kappas'][1],alpha=a,
                    accepted=int(applied>0),k_test=k_test,base_mse=mse,delta_mse=mse-np.mean(new**2),
                    raw=gain(1.),half=gain(.5),scaled=gain(a),gated=gain(applied),
                    delta_neg=inv(y,b+applied*d)-inv(y,b),
                    delta_q99=np.quantile(abs(new),.99)-np.quantile(abs(e),.99),
                    delta_err3=np.mean(abs(new)>3)-np.mean(abs(e)>3),
                    ridge=1-np.mean((y-R[i][m]@F)**2)/mse))
    frame=pd.DataFrame(rows)
    tasks=frame.groupby(['panel','day','direction']).mean(numeric_only=True).reset_index()
    tasks['nonbenefit']=((tasks.accepted>0)&(tasks.delta_mse<=0)).astype(int)
    for name,z in [('scale_libraries',frame),('scale_tasks',tasks)]:
        z.to_csv(dest/(name+'.tsv'),sep='\t',index=False,float_format='%.10g')
    print(tasks.to_string(index=False))
    print('null accepts', {p:sum(a['local'] for r in log.values() if r['panel']==p
                                          for a in r['null'].values()) for p in (0,1)})

if __name__=='__main__':
    neural,eb,out,ref=map(Path,sys.argv[1:5])
    workers,gain,floor=train(neural,out/'develop')
    for name in ('rule.json','neural_null.npz'):
        assert (ref/'discovery'/name).read_bytes()==(out/'develop'/name).read_bytes()
    s=Study(eb,'EB',0)
    threshold=json.loads((ref/'discovery/local.json').read_text())['cutoff']
    choose(s,workers,gain,floor,threshold,out)
    score(s,workers,out,ref)
