import pandas as pd,numpy as np
S=1-2*((np.arange(65536)[:,None]>>np.arange(16))&1)
def p(d):
    n=len(d);s=S[:2**n,:n];return (np.abs(s@d)/n>=abs(d.mean())-1e-12).mean()
d=pd.concat([pd.read_csv(f'res_{k}.tsv',sep='\t') for k in('shared','private','perm','a01','a09')])
pd.set_option('display.width',250)
print(d.groupby(['task','alpha','latency','wiring','lateral'])[['test20','test_end','test_best','train_end','share_h','share_z','edges','direct_frac','step20']].mean().round(3).to_string())
print('missing',d.test20.isna().groupby(d.task).sum().to_dict())
rows=[]
def add(name,a,b,m,t,fam):
    x=a.set_index('seed')[m].sub(b.set_index('seed')[m]).dropna().values
    if len(x)<6: return
    rng=np.random.default_rng(1);bs=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    rows.append((fam,t,name,m,len(x),x.mean(),*np.quantile(bs,[.025,.975]),(x<0).sum(),p(x)))
for t in('shared','private','perm'):
    q=d[(d.task==t)&(d.alpha==.3)]; g=lambda l,la,w:q[(q.lateral==l)&(q.latency==la)&(q.wiring==w)]
    for m in('test20','test_end'):
        for w in(0,1): add(f'latency|wire{w}',g('none','early',w),g('none','final',w),m,t,'main');add(f'reversed-early|wire{w}',g('none','reversed',w),g('none','early',w),m,t,'main');add(f'reversed-final|wire{w}',g('none','reversed',w),g('none','final',w),m,t,'main')
        for la in('final','early'): add(f'wiring|{la}',g('none',la,1),g('none',la,0),m,t,'main')
        for l in('inhibit','excite','hat','learned','random'):
            for la in('final','early'):
                for w in(0,1): add(f'{l}|{la}|w{w}',g(l,la,w),g('none',la,w),m,t,'lat.3')
for al in(.1,.9):
    for l in('inhibit','excite','learned'):
        for la in('final','early'):
            for w in(0,1):
              for m in('test20','test_end'):
                a=d[(d.task=='shared')&(d.alpha==al)&(d.lateral==l)&(d.latency==la)&(d.wiring==w)];b=d[(d.task=='shared')&(d.alpha==.3)&(d.lateral=='none')&(d.latency==la)&(d.wiring==w)]
                add(f'{l}|{la}|w{w}|a{al}',a,b,m,'shared','sweep')
r=pd.DataFrame(rows,columns='family task contrast metric n diff lo hi wins p'.split())
o=r.p.argsort();q=(r.p.values[o]*len(r)/np.arange(1,len(r)+1));q=np.minimum.accumulate(q[::-1])[::-1];r.loc[o,'q_BH']=np.minimum(q,1)
r.round(5).to_csv('contrasts.tsv',sep='\t',index=False);print(r.round(4).to_string())
