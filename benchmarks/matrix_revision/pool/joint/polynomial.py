from conditional import *
from conditional_check import contrasts

def run_poly(seed,case):
    store={}
    def learner(x,y,v,rv,name,order):
        if not store:
            start=perf_counter()
            five,w=discover(x,y)
            store['five']=five
            store['w']=w
            store['base']=perf_counter()-start
            store['six']=five+[iterate(x,y,k=5)[-1]]
            store['long']=perf_counter()-start
        bank=store['five'] if name=='five' else store['six']
        start=perf_counter()
        if name not in ('five','six'):
            h=bank[1]+bank[3]
            if name=='shuffle':
                idx=np.random.default_rng(seed+901).permutation(h.shape[-1])
                h=h[:,idx][:,:,idx]
            h2=h@h
            bank=bank+([h2] if name=='square' else [h2,h2@h,h2@h2])
        if name=='conditional':
            b=evidence(v,rv,bank,'polynomial')
            err=rv-proj(v,b)
            gain=(dot(rv,rv)-dot(err,err))/((err*err).mean(1,keepdims=True)+1e-9)
            b*=expit(.5*gain-len(bank))[:,:,None]
        else:
            b=predict(v,rv,bank,'energy')
        store[name+'_ms']=1000*(perf_counter()-start+store['base' if name=='five' else 'long'])
        return b,store['w']
    for row in trial(seed,case,methods=['five','six','square','poly','conditional','shuffle'],learner=learner):
        row['ms']=store[row['method']+'_ms']
        yield row

if __name__=='__main__':
    rows=[]
    for seed in range(30001,30017):
        for case in ['mixed','unrelated','shared','aligned','small','perm']:
            rows.extend(run_poly(seed,case))
        print(seed,flush=True)
        df=pd.DataFrame(rows)
        df.to_csv('poly.tsv',sep='\t',index=False,float_format='%.9g')
    df.groupby(['case','method']).mean().drop(columns='seed').to_csv('poly_means.tsv',sep='\t',float_format='%.6g')
    contrasts('poly',[('poly','six'),('poly','shuffle'),('square','six'),('conditional','poly'),('conditional','six'),('poly','five')])
