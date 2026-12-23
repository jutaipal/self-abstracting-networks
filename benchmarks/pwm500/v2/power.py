"""Power-law PWM assignments. No benchmark truth enters training."""
import numpy as np
from data import Panel,M,C

class PowerPanel(Panel):
    def __init__(self,path,seed,mode='independent'):
        super().__init__(path,seed)
        rng=self.rng(805)
        rank=rng.permutation(np.arange(1,M+1))
        self.rate=rank.astype(float)**-1.35
        self.rate/=self.rate.sum()
        active=np.where(self.kind>0)[0]
        ordered=active[np.argsort(rank[active])]
        self.rare=rank>M*3//4
        self.common=rank<=M//4
        # Partially couple ranks, keeping all four combinations possible.
        order=rng.permutation(ordered)
        if mode!='independent':
            if mode not in ('aligned','opposed'): raise ValueError(mode)
            fixed=rng.random(500)<.65
            desired=ordered if mode=='aligned' else ordered[::-1]
            order[fixed]=desired[fixed]
            order[~fixed]=rng.permutation(desired[~fixed])
        amp=120*np.arange(1,501)**(-np.log(120)/np.log(500))
        self.weights[order]=np.sign(self.weights[order])*amp[:,None]
        self.kind[order]=np.where(amp>=4,2,1)
        self.groups={f'{r}_{a}':mask&(self.kind==k) for r,mask in
                     [('rare',self.rare),('common',self.common)]
                     for a,k in [('strong',2),('weak',1)]}
        if not all(mask.any() for mask in self.groups.values()):
            raise ValueError('Empty frequency by effect cell')
        self.mode=mode
