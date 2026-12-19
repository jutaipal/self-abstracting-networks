"""Motif-level proximal updates in the Fisher metric at the initial alpha."""
import numpy as np
from model import dot,Model,prepare

def group(m,z):
    return np.add.reduceat(z.sum(axis=1),m.off[:-1])/m.width

def evidence(m,x,bg,y):
    # Four disjoint gradient estimates at one fixed model, before any shape step.
    # Pilot data are also used in training, so agreement is a regularisation heuristic.
    folds=np.array_split(np.random.default_rng(451).permutation(len(y)),4)
    gradients=[]
    for fold in folds:
        g=np.zeros_like(m.log)
        for ix in np.array_split(fold,20):
            g+=m.step(x[ix],bg[ix],m.init,y[ix])[1]*len(ix)/len(fold)
        gradients.append(g)
    p=m.anchor(m.init[0])
    gs=np.array(gradients)
    g=gs.mean(0)
    power=group(m,g*g/p)
    noise=group(m,np.sum((gs-g)**2,axis=0)/12/p)
    reliability=np.maximum(0,1-noise/np.maximum(power,1e-30))
    u=g/p/np.sqrt(np.maximum(power,1e-30))[m.j,None]
    return reliability,u,power,noise

def prox(m,p,old,trial,k,threshold):
    # Minimise .5||z-trial||² + .5 k ||z||² + threshold ||z-old||
    # in each motif's RMS Fisher norm. The zero-motion case includes equality.
    force=trial-(1+k[m.j,None])*old
    v=force-dot(p,force)
    size=np.sqrt(group(m,p*v*v))
    frac=np.maximum(0.,1-threshold/np.maximum(size,1e-30))/(1+k)
    return old+frac[m.j,None]*force,float(np.mean(size<=threshold))

def build(m,name):
    p=m.anchor(m.init[0])
    k=np.full(50,.001)
    threshold=0.
    project=False
    if name in ('adaptive','polish','polish_drag','filter'):
        q=np.load('evidence.npz')
        r,u=q['r'],q['u']
        k=.00010+.002*(1-r)
        project=name!='adaptive'
        if name=='filter':
            k=np.zeros(50)
    elif name not in ('spring','spring_drag','drag'):
        raise ValueError(name)
    if name=='drag':
        k=np.zeros(50)
    if name in ('spring_drag','polish_drag','drag'):
        threshold=.00008
    def apply(old,proposal):
        if project:
            step=proposal-old
            step-=dot(p,step)
            along=group(m,p*step*u)[m.j,None]*u
            # Preserve the common direction. Weaken the orthogonal part on low agreement.
            proposal=old+along+(.25+.75*r[m.j,None])*(step-along)
        return prox(m,p,old,proposal,k,threshold)
    return apply

if __name__=='__main__':
    d=np.load('scaled.npz')
    x,bg=prepare(d['x'][:300000])
    r,u,power,noise=evidence(Model(),x,bg,d['y'][:300000].astype(float))
    np.savez_compressed('evidence.npz',r=r,u=u)
    np.savetxt('evidence.tsv',np.c_[np.arange(50),power,noise,r],delimiter='\t',
               header='index\tpower\tnoise\treliability',comments='')
    print('reliability quantiles',np.quantile(r,[0,.25,.5,.75,1]))
