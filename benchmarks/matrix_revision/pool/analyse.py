import pandas as pd
from scipy.stats import t
df=pd.read_csv('confirm.tsv',sep='\t')
assert not df.duplicated(['case','n','seed','method']).any()
metrics=['mse','weak','strong','private','false','coef','ms','mass']
group=df.groupby(['case','n','method'])
assert group.size().eq(32).all()
group[metrics].mean().to_csv('means.tsv',sep='\t',float_format='%.7g')
rows=[]
for (case,n),block in df.groupby(['case','n']):
    for method,base in [('learned','local'),('agree','local'),('agree_strict','local_strict'),('agree_strict','local'),('agree','agree_shuffled'),('agree','agree_only'),('agree_split','split_local')]:
        if method not in set(block.method): continue
        def get(m):
            return block[block.method==m].set_index('seed')[metrics]
        for label,v in (get(method)-get(base)).items():
            if not v.count(): continue
            assert len(v.dropna())==32
            delta=v.mean()
            half=t.ppf(.975,len(v)-1)*v.sem()
            rows.append([case,n,method,base,label,delta,delta-half,delta+half])
pd.DataFrame(rows,columns='case n method baseline metric delta lower upper'.split()).to_csv('paired.tsv',sep='\t',index=False,float_format='%.7g')
