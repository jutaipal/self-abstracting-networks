from mine import *
rows=[]
for fn in sorted(Path('tables').glob('*.tsv')):
    animal,level,source,seed,cut,kind=fn.stem.split('_')
    df=pd.read_csv(fn,sep='\t')
    null=df[names].to_numpy()[1:]
    obs=df[names].to_numpy()[0]
    mean=null.mean(0)
    sd=null.std(0,ddof=1)
    # local maxima in either direction, restrict to patterns with support for the relevant tail
    def peaks(x,y):
        score={}
        for i,t in enumerate(types):
            if x[i]<5 or x[i]<=y[i]:continue
            g=nx.triad_graph(t)
            key=fm.canonical_c([0]*3,nx.to_numpy_array(g))
            score[key]=(x[i]+1)/(y[i]+1)
        return {triad(k) for k,v in fm.local_maxima(score,threads=1)} if score else set()
    up=peaks(obs,mean)
    down=peaks(mean,obs)
    for j,k in enumerate(names):
        v=null[:,j]
        low=(1+(v<=obs[j]).sum())/(1+len(v))
        high=(1+(v>=obs[j]).sum())/(1+len(v))
        rows.append([animal,level,source,int(seed),int(cut),kind,k,obs[j],mean[j],sd[j],v.min(),v.max(),obs[j]/mean[j] if mean[j]>0 else np.nan, min(1,2*min(low,high)),len(v),'high' if k in up else 'low' if k in down else ''])
cols='animal level source seed threshold control motif observed expected sd low high fold p_two draws peak'.split()
r=pd.DataFrame(rows,columns=cols)
r.to_csv('estimates.tsv',index=False,sep='\t',float_format='%.7g')
idx=['animal','level','threshold','control','motif']
a=r.query('source=="bio"').set_index(idx)
for src in ['trained','init','delta']:
    b=r.query('source==@src').groupby(idx)
    a[src+'_n']=b.size()
    a[src+'_avg_obs']=b['observed'].mean()
    a[src+'_avg_exp']=b.expected.mean()
    a[src+'_fold']=b['observed'].sum()/b.expected.sum().replace(0,np.nan)
    a[src+'_min']=b.fold.min()
    a[src+'_max']=b.fold.max()
a['bio_over_trained']=a.fold/a.trained_fold.replace(0,np.nan)
a=a.reset_index()
a.to_csv('comparison.tsv',index=False,sep='\t',float_format='%.7g')
q=a.query('threshold==1 and level in ["early","higher"]')
print(q.pivot(index='motif',columns=['animal','level','control'],values='fold').round(2).to_string())
print(q.query('control=="degree"').pivot(index='motif',columns=['animal','level'],values='trained_fold').round(3).to_string())
acc=[]
for f in sorted(Path('models').glob('*.npz')):
    acc.append([f.stem[:-4],int(f.stem[-4:]),*np.load(f)['acc']])
d=pd.DataFrame(acc,columns=['matched_to','seed','dense','pruned','refit'])
print(d.groupby('matched_to').mean())
d.to_csv('accuracy.tsv',index=False,sep='\t')
