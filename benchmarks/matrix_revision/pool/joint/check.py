from joint import *
from scipy.stats import t
df=pd.read_csv('fresh.tsv',sep='\t')
assert len(df)==16*6*10 and not df.duplicated(['seed','case','method']).any()
a=pd.DataFrame(trial(25001,'shared')).drop(columns='ms')
b=df.query("seed==25001 and case=='shared'").drop(columns='ms')
pd.testing.assert_frame_equal(a,b,rtol=1e-8,atol=1e-10)
# Check conditional fit against direct normal equations
g=np.random.default_rng(145)
x=g.normal(size=(T,V,D))
r=g.normal(size=(T,V))
m=g.normal(size=(2,T,D,D))
s=np.stack([proj(x,j) for j in m],axis=-1)
coef=np.linalg.solve(s.transpose(0,2,1)@s+np.eye(2)*1e-6,s.transpose(0,2,1)@r[:,:,None])
np.testing.assert_allclose(calibrate(x,r,*m),(m*coef.transpose(1,0,2)[:,:,:,None]).sum(0),atol=1e-10)
rows=[]
for case,block in df.groupby('case'):
    for measure in ['mse','weak','private','axes','false']:
        wide=block.pivot(index='seed',columns='method',values=measure)
        for model in ['joint','stack','subtract','inclusive','sharp']:
            for base in ['local','stack']:
                if base==model: continue
                d=wide[model]-wide[base]
                if not d.count(): continue
                assert d.count()==16
                half=t.ppf(.975,15)*d.sem()
                rows.append([case,measure,model,base,d.mean(),d.mean()-half,d.mean()+half])
pd.DataFrame(rows,columns='case measure model base delta low high'.split()).to_csv('paired.tsv',sep='\t',index=False,float_format='%.7g')
print('Reproduction and normal equations checks passed')
