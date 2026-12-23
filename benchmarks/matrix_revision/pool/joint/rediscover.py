from conditional import *
from conditional_check import contrasts
from scipy.optimize import linear_sum_assignment

def run_recovery(seed,case):
    store={}
    def learner(x,y,v,rv,name,order):
        if not store:
            start=perf_counter()
            five,w=discover(x,y)
            store['bank']=five+[iterate(x,y,k=5)[-1]]
            store['w']=w
            store['common']=perf_counter()-start
        start=perf_counter()
        w=store['w']
        bank=store['bank']
        if name!='six':
            q=dot(w,w)
            a=(w+q*np.eye(T))/(1+q)
            h=bank[1]
            f=np.eye(h.shape[1])-h@h/((h*h).sum((1,2))[:,None,None]+1e-10)
            f=f@f
            f=f@f
            major=h-h@f
            s=proj(x,major)
            r=y-s*dot(s,y)/(dot(s,s)+1e-9)
            candidate=iterate(x,y if name=='raw' else r,None if name=='local_resid' else a,steps=8,k=3)[-1]
            if name=='complement': candidate=f@candidate@f
            bank=bank+[candidate]
        b=predict(v,rv,bank,'energy')
        store[name+'_ms']=1000*(store['common']+perf_counter()-start)
        return b,w
    def audit(name,u,beta,b):
        values,vec=np.linalg.eigh(b)
        ok=[]
        for i in range(T):
            if not beta[i,2]:continue
            idx=np.argsort(-np.abs(values[i]))[:4]
            overlap=(u[i].T@vec[i][:,idx])**2
            rows,cols=linear_sum_assignment(-overlap)
            j=cols[2]
            ok.append(overlap[2,j]>.5 and values[i,idx[j]]>0)
        store[name+'_axis']=np.mean(ok) if ok else np.nan
    for row in trial(seed,case,methods=['six','rediscover','raw','local_resid','complement'],learner=learner,audit=audit):
        row['ms']=store[row['method']+'_ms']
        row['weak_axis']=store[row['method']+'_axis']
        yield row

if __name__=='__main__':
    rows=[]
    for seed in range(31001,31017):
        for case in ['mixed','shared','unrelated','small','aligned','perm']:
            rows.extend(run_recovery(seed,case))
        print(seed,flush=True)
        df=pd.DataFrame(rows)
        df.to_csv('recovery.tsv',sep='\t',index=False,float_format='%.9g')
    df.groupby(['case','method']).mean().drop(columns='seed').to_csv('recovery_means.tsv',sep='\t',float_format='%.6g')
    contrasts('recovery',[('rediscover','six'),('rediscover','raw'),('rediscover','local_resid'),('complement','rediscover'),('complement','six')])
