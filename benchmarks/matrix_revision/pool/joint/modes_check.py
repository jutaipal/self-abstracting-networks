from modes import *
from scipy.stats import t
g=np.random.default_rng(17)
v=g.normal(size=(T,192,D))
rv=g.normal(size=(T,192))
bank=list(g.normal(size=(6,T,D,D)))
bank[-1]=bank[0].copy()
a=np.stack([proj(v,m) for m in bank],axis=-1)
scale=np.sqrt((a*a).sum(1,keepdims=True)+1e-8)
a=a/scale
w=np.linalg.solve(a.transpose(0,2,1)@a+.05*np.eye(len(bank)),a.transpose(0,2,1)@rv[:,:,None])[:,:,0]/scale[:,0,:]
target=(np.stack(bank,axis=1)*w[:,:,None,None]).sum(1)
np.testing.assert_allclose(readout(v,rv,bank),target,atol=1e-10,rtol=1e-8)
print('Newton-Schulz matches dense ridge with a duplicated column')
q=np.linalg.qr(g.normal(size=(D,D)))[0]
x=g.normal(size=(T,384,D))
y=g.normal(size=(T,384))
order=g.permutation(T)
for method in ['light','open','guard']:
    b,_=learner(x,y,v,rv,method,order)
    rot,_=learner(x@q,y,v@q,rv,method,order)
    np.testing.assert_allclose(rot,q.T@b@q,rtol=1e-7,atol=1e-8)
print('Rotation equivariance passed')
df=pd.read_csv('modes_fresh.tsv',sep='\t')
ref=pd.DataFrame(trial(26001,'shared',methods=methods,learner=learner))
pd.testing.assert_frame_equal(ref.drop(columns='ms'),df.iloc[:len(ref)].drop(columns='ms'),rtol=1e-7,atol=1e-8)
print('First seed reproduced')
assert len(df)==16*6*len(methods) and not df.duplicated(['case','method','seed']).any()
rows=[]
for case,block in df.groupby('case'):
    for measure in ['mse','weak','private','private_axis','axes','false','ms']:
        wide=block.pivot(index='seed',columns='method',values=measure)
        for model,base in [('light','stack'),('open','stack'),('open','light'),('light','scramble'),('guard','light'),('guard','stack'),('open','local')]:
            d=wide[model]-wide[base]
            if not d.count(): continue
            assert d.count()==16
            half=t.ppf(.975,15)*d.sem()
            rows.append([case,measure,model,base,d.mean(),d.mean()-half,d.mean()+half])
pd.DataFrame(rows,columns='case measure model base delta low high'.split()).to_csv('modes_pairs.tsv',sep='\t',index=False,float_format='%.7g')
