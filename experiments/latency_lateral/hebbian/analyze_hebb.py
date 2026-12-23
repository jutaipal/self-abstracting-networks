"""Paired exact sign-flip tests for the Hebbian pilot. Usage: analyze_hebb.py RESULTS_DIR"""
import sys,numpy as np,pandas as pd
R=sys.argv[1]; S=1-2*((np.arange(65536)[:,None]>>np.arange(16))&1)
def p(x):
    n=len(x);s=S[:2**n,:n];return (np.abs(s@x)/n>=abs(x.mean())-1e-12).mean()
d=pd.concat([pd.read_csv(f'{R}/{t}_a{a}.tsv',sep='\t') for t in('shared','private','perm') for a in('03','09') if not(t=='perm' and a=='09')])
M=['test20','test10','test_end','train_end','share_h','share_z','step20','edges','direct_frac','latsum_h','latsum_z']
m=d.groupby(['task','alpha','wiring','lateral'])[M].mean(); m.round(4).to_csv(f'{R}/means.tsv',sep='\t'); print(m.round(3).to_string())
print('threshold never reached:\n',d.groupby(['task','alpha','wiring'])[['test20','test10']].agg(lambda v:int(v.isna().sum())).to_string())
rows=[];rng=np.random.default_rng(1)
for (t,a,w),q in d.groupby(['task','alpha','wiring']):
    for metric in('test20','test10','test_end','share_h','share_z'):
        P=q.pivot(index='seed',columns='lateral',values=metric)
        for x,y in[(k,k+'_shuf') for k in('hebb','signed','anti')]+[(k,'none') for k in('hebb','hebb_shuf','signed','anti','excite')]+[('hebb','excite')]:
            v=(P[x]-P[y]).dropna().values
            if len(v)<6: continue
            b=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
            rows.append((t,a,w,metric,x,y,len(v),P[y].mean(),P[x].mean(),v.mean(),*np.quantile(b,[.025,.975]),int((v<0).sum()),p(v)))
r=pd.DataFrame(rows,columns='task alpha wiring metric arm control n control_mean arm_mean diff lo hi n_lower p'.split())
pr=(r.task=='shared')&(r.alpha==.3)&(r.metric=='test20')&(r.arm=='hebb')&(r.control=='hebb_shuf'); assert pr.sum()==2
r['family']=np.where(pr,'primary','secondary'); r['p_adj']=np.nan
u=r[pr].sort_values('p'); r.loc[u.index,'p_adj']=np.minimum(np.maximum.accumulate(u.p.values*[2,1]),1)   # Holm
u=r[~pr].sort_values('p'); q=u.p.values*len(u)/np.arange(1,len(u)+1); r.loc[u.index,'p_adj']=np.minimum(np.minimum.accumulate(q[::-1])[::-1],1)   # BH
r.round(5).to_csv(f'{R}/contrasts.tsv',sep='\t',index=False)
print(r[pr].round(4).to_string()); print('secondary contrasts',(~pr).sum()); print(r[(~pr)&(r.p_adj<.05)].round(4).to_string())
