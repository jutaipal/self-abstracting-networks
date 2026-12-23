import pandas as pd,numpy as np
exec(open('analyze.py').read().split("d=pd.concat")[0])
for t in('shared','private'):
    d=pd.read_csv(f'fine_{t}.tsv',sep='\t');print(t,'missing',d.test20.isna().sum())
    P=d.pivot_table(index='seed',columns=['lateral','latency','wiring'],values='test20');Q=d.pivot_table(index='seed',columns=['lateral','latency','wiring'],values='step20')
    C=[(('none','early',w),('none','final',w)) for w in(0,1)]+[(('none','reversed',w),('none','final',w)) for w in(0,1)]+[(('none','reversed',w),('none','early',w)) for w in(0,1)]+[(('none',l,1),('none',l,0)) for l in('final','early')]+[((l,a,w),('none',a,w)) for l in('inhibit','excite','hat','learned','random') for a in('final','early') for w in(0,1)]
    o=[]
    for a,b in C:
        x=(P[a]-P[b]).dropna().values;o.append((a,b,P[b].mean(),P[a].mean(),x.mean(),(x<0).sum(),len(x),Q[a].mean()-Q[b].mean(),p(x)))
    r=pd.DataFrame(o,columns='a b base arm diff wins n dstep p'.split());k=r.p.argsort().values;q=r.p.values[k]*len(r)/np.arange(1,len(r)+1);r.loc[k,'q']=np.minimum(np.minimum.accumulate(q[::-1])[::-1],1)
    print(r.round(4).to_string());r.to_csv(f'fine_contrasts_{t}.tsv',sep='\t',index=False)
# exploratory: latency/laterals interaction with wiring on end error
