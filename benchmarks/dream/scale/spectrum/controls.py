"""Control for residual fitting at fixed feature bank and for model averaging."""
import numpy as np
from short import kmers,StandardScaler,Ridge
from fit import fit,N
x=np.load('x.npy')
y=np.load('y.npy').astype(float)-np.load('pos.npy')
fit(x,y,8,'resflat',parity=False,flat=True)
fit(x,y,8,'resnoparity',parity=False)
X=kmers(x[:N],5)
sc=StandardScaler(with_mean=False,copy=False)
X=sc.fit_transform(X)
V=sc.transform(kmers(x[N:N+20000],5))
best=None
for alpha in [100,1000,10000,100000,300000,1000000]:
    model=Ridge(alpha=alpha,solver='lsqr',tol=1e-4,max_iter=150).fit(X,y[:N])
    mse=np.mean((model.predict(V)-y[N:N+20000])**2)
    print(alpha,mse,flush=True)
    if best is None or mse<best[0]: best=(mse,model)
model=best[1]
pred=[model.predict(X)]
del X
for batch in np.array_split(x[N:],8):
    pred.append(model.predict(sc.transform(kmers(batch,5))))
np.save('resshort.npy',np.concatenate(pred))
