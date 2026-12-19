"""Train matched shape corrections. Only validation outcomes select the epoch."""
import csv,sys,time
from pathlib import Path
import numpy as np
from model import Model,prepare,shape
N=300000
BATCH=2048
EPOCHS=8
LR=.001

class Adam:
    def __init__(self,params):
        self.m=[np.zeros_like(p) for p in params]
        self.v=[np.zeros_like(p) for p in params]
        self.t=0

    def move(self,params,grads):
        self.t+=1
        out=[]
        for p,g,m,v in zip(params,grads,self.m,self.v):
            m*=.9
            m+=.1*g
            v*=.999
            v+=.001*g*g
            out.append(p-LR*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8))
        return out

def train(name,seed,m,x,bg,y,rule,fast):
    params=[v.copy() for v in m.init]
    opt=Adam(params)
    rng=np.random.default_rng(seed)
    divergence=name.startswith('kl_')
    cap=.2 if name=='wide_tv' else (name!='free' and not divergence)
    if divergence:
        from divergence import move
        z=np.load('evidence.npz')
        evidence=z['r'],z['u']
    stem=('fast_' if fast else '')+f'{name}_{seed}'
    best=np.inf
    start=time.time()
    with open(stem+'.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('epoch validation_mse mean_tv max_tv tv_ge_0.1 mean_kl frozen_fraction seconds'.split())
        for epoch in range(EPOCHS+1):
            frozen=[]
            if epoch:
                for ix in np.array_split(rng.permutation(N),int(np.ceil(N/BATCH))):
                    grad=m.step(x[ix],bg[ix],params,y[ix],cap)
                    new=opt.move(params,grad)
                    if fast:
                        new[1]=params[1]+3*(new[1]-params[1])
                    if divergence:
                        new[1],held=move(m,name,params[1],new[1],new[0],evidence)
                        frozen.append(held)
                    elif rule is not None:
                        new[1],held=rule(params[1],new[1])
                        frozen.append(held)
                    params=new
            pred=m.predict(x[N:],bg[N:],params,cap)
            loss=np.mean((pred-y[N:])**2)
            p=m.anchor(params[0])
            e=shape(p,params[1],cap)[0]
            tv=.5*np.abs(e-p).sum(1)
            assert np.isfinite(loss) and (not cap or tv.max()<=(.20000001 if name=='wide_tv' else .10000001))
            if loss<best:
                best=loss
                np.savez_compressed(stem+'.npz',a=params[0],delta=params[1],fc=params[2],epoch=epoch)
            row=[epoch,loss,tv.mean(),tv.max(),int((tv>=.1-1e-9).sum()),(e*np.log(e/p)).sum(1).mean(),
                 np.mean(frozen) if frozen else 0,time.time()-start]
            w.writerow(row)
            f.flush()
            print(stem,epoch,round(loss,6),round(tv.max(),5),row[4],round(row[6],3),round(row[7],1),flush=True)

if __name__=='__main__':
    data=np.load('scaled.npz')
    x,bg=prepare(data['x'][:320000])
    y=data['y'][:320000].astype(float)
    m=Model()
    for item in sys.argv[1:]:
        name,seed=item.split(':')
        fast=name.startswith('fast_')
        name=name.removeprefix('fast_')
        rule=None
        if name not in ('leash','free','wide_tv') and not name.startswith('kl_'):
            from mechanics import build
            rule=build(m,name)
        train(name,int(seed),m,x,bg,y,rule,fast)
