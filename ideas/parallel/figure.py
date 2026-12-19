"""Trace the first replication seed. Plot unrounded projections on unseen rows."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import bands
from product import base


def trace(geometry):
    (x,y,_,_),(t,_,r,*_) = bands.sample(26101,4,geometry,2048)
    mu = x.mean(0)
    x = x-mu
    inverse = np.linalg.solve(x.T@x,x.T)
    weak = (y*base(x,y,x)<0).astype(float)
    w = inverse@(weak-weak.mean())
    steps = []
    for _ in range(9):
        p = x@w
        scale = 2./np.sqrt(np.mean(p**2))
        steps.append(((t-mu)@w)*scale)
        w = inverse@(2*np.clip(np.rint((p*scale+4)*.5),0,4)-4)
    return r,np.stack(steps)


def main():
    ink,blue,red = '#182e42','#28628a','#cf491d'
    fig,axes = plt.subplots(1,2,figsize=(10.5,5),sharey=True)
    fig.subplots_adjust(top=.76,bottom=.20,left=.085,right=.985,wspace=.1)
    fig.text(.035,.926,'Do new inputs fall into bands?',size=18,weight='bold',color=ink)
    fig.text(.035,.858,'Four-feature switch  /  First replication seed  /  Same labels and rotation in both panels',size=10.5,color=ink)
    for ax,geometry,title in zip(axes,('binary','continuous'),('Binary switch inputs','Continuous switch inputs')):
        r,v = trace(geometry)
        rng = np.random.default_rng(12)
        for i in (0,2,4,6,8):
            x = i+rng.uniform(-.36,.36,len(r))
            for mask,c,alpha in ((~r,blue,.12),(r,red,.58)):
                ax.scatter(x[mask],v[i,mask],s=4,alpha=alpha,c=c,edgecolors='none')
        ax.set_title(title,loc='left',fontsize=12,color=ink,pad=8,weight='bold')
        ax.set_xticks(range(0,9,2))
        ax.set_yticks(range(-8,9,2))
        ax.set_xlim(-.85,8.85)
        ax.set_ylim(-9,9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dee5eb',lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=4,colors=ink,labelsize=9)
        ax.set_xlabel('Projection rounds',fontsize=10,color=ink)
    axes[0].set_ylabel('Unrounded score on test inputs',fontsize=10,color=ink)
    handles = [Line2D([],[],marker='o',color=c,lw=0,label=l) for c,l in
               ((blue,'Ordinary cases'),(red,'Rare sign reversals'))]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,fontsize=10,bbox_to_anchor=(.5,.005))
    fig.savefig(Path(__file__).with_name('projection.png'),dpi=160,facecolor='white')


if __name__=='__main__':
    main()
