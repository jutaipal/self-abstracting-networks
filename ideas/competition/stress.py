"""Vary training-state coverage and observation noise. No validation or test labels in extraction."""
import numpy as np
import deep
import recover as rec
from recording import sharpen
from run import write


def case(seed,size,noise,null=False):
    scale = 5
    x,y,_,xt,eff = rec.make(seed,scale,'dense',noise,null)
    _,_,probe = rec.trial.task(seed,scale,'dense')
    x,y,t = x[:size],y[:size],probe[1][:size]
    rng = np.random.default_rng(seed+482)
    swaps = np.stack([x-t+rng.permutation(t) for _ in range(2)])
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    wp,_ = net[0]
    pred = deep.forward(x,net)[1]
    raw = deep.forward(xt,net)[1]
    mat,mean,_ = rec.factors(x,wp,'paired',seed,swaps)
    def risk(out):
        return np.mean((out-(0. if null else eff@[2.,-3.]))**2)
    for rounds in (0,3,10):
        m = sharpen(x,mat,mean,rounds)
        a,b = (x-mean)@m,(xt-mean)@m
        nodes,beta = rec.fit(a>0,pred)
        results = rec.measure_rule(b>0,nodes,beta,eff)
        values = rec.predict(b>0,nodes,beta)
        yield dict(seed=seed,size=size,noise=noise,null=int(null),rounds=rounds,
                   rank=m.shape[1],defect=np.mean((abs(a)-1)**2),
                   nested=results['nested'] if not null else '',
                   rules=len(nodes),original=risk(raw),risk=risk(values),
                   centered_risk=risk(values-values.mean()),mean=values.mean())


if __name__=='__main__':
    settings = [(128,0.,False),(128,.5,False),(128,1.,False),
                (96,0.,False),(96,.5,False),(64,0.,False),(128,0.,True)]
    write('stress.tsv',[r for seed in range(10171,10187) for args in settings for r in case(seed,*args)])
