"""Exploratory ablation. Static threshold at every proposal, zero sliding friction."""
import sys
import numpy as np
from train import train
from model import Model,dot,prepare
from mechanics import group,prox

def static(m,threshold):
    p=m.anchor(m.init[0])
    k=.001
    def apply(old,trial):
        force=trial-(1+k)*old
        force-=dot(p,force)
        stuck=np.sqrt(group(m,p*force**2))<=threshold
        # Keep displacement on a stuck step. Release to the full spring solution.
        return np.where(stuck[m.j,None],old,trial/(1+k)),stuck.mean()
    return apply

if __name__=='__main__':
    name=sys.argv[1]
    threshold={'static':.00008,'static_high':.00020}[name]
    d=np.load('scaled.npz')
    x,bg=prepare(d['x'][:320000])
    m=Model()
    train(name,1729,m,x,bg,d['y'][:320000].astype(float),static(m,threshold),False)
