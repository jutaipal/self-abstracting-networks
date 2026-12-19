"""Extra-data control. Repeat the span-8 and slope correction on the new rows."""
import numpy as np
from features import Pooled
from spectrum import estimate,solve

N=300000

def refresh(x,y,k,tilt):
    train=Pooled(x[:N],k,tilt)
    val=Pooled(x[N:],k,tilt)
    tau,_=estimate(train,y[:N])
    trials=[]
    for noise in (1.,4.,16.,64.):
        b,m=solve(train,y[:N],tau,noise)
        p=m+val.forward(b)
        mse=np.mean((p-y[N:])**2)
        print(k,noise,mse,flush=True)
        trials.append((mse,noise,b,m,p))
    _,noise,b,m,p=min(trials,key=lambda row:row[0])
    return np.r_[m+train.forward(b),p],b,m,noise

def predict_update(x,params):
    z=np.zeros(len(x))
    for k in (8,6):
        z+=Pooled(x,k,k==6).forward(params[f'b{k}'])+params[f'm{k}']
    return z

if __name__=='__main__':
    data=np.load('second.npz')
    x=data['x']
    y=data['y']-np.load('stage.npy',mmap_mode='r')[:,0]
    a,b,m,h=refresh(x,y,8,False)
    c,d,t,u=refresh(x,y-a,6,True)
    np.savez_compressed('update.npz',b8=b,m8=m,h8=h,b6=d,m6=t,h6=u)
    np.save('update.npy',a+c)
