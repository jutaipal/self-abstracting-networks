from polynomial import *
# Compare polynomial conditional mean to direct covariance calculation.
g=np.random.default_rng(30)
x=g.normal(size=(T,24,32))
y=g.normal(size=(T,24))
bank=g.normal(size=(9,T,32,32))
bank[8]=bank[7]
pred=evidence(x,y,bank,'polynomial')
columns=np.stack([proj(x,m) for m in bank],axis=-1)
scales=np.sqrt((columns*columns).sum(1,keepdims=True)+1e-8)
mats=[]; scores=[]
for bits in product([0.,1.],repeat=3):
    a=columns*np.array((1.,)*6+bits)/scales
    cov=np.eye(24)+20*a@a.transpose(0,2,1)
    sol=np.linalg.solve(cov,y[:,:,None])
    scores.append(-.5*(np.linalg.slogdet(cov)[1]+24*np.log((sol[:,:,0]*y).sum(1)+1e-10)))
    coef=20*(a.transpose(0,2,1)@sol)[:,:,0]/scales[:,0,:]
    mats.append((bank*coef.T[:,:,None,None]).sum(0))
want=(np.array(mats)*softmax(np.array(scores),axis=0)[:,:,None,None]).sum(0)
np.testing.assert_allclose(pred,want,rtol=1e-8,atol=1e-10)
df=pd.read_csv('poly.tsv',sep='\t')
assert len(df)==576
pd.testing.assert_frame_equal(pd.DataFrame(run_poly(30001,'mixed')).drop(columns='ms'),df.iloc[:6].drop(columns='ms'),rtol=1e-7,atol=1e-9)
print('Passed polynomial posterior, duplicated channels and first seed replay')
