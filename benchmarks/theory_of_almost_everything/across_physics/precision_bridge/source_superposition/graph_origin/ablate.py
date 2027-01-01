"""Post hoc information ablation. No access to edge phases or phase-selected designs."""
from itertools import product
import json
import numpy as np
from terrain import SEEDS,OUT,save,layout,ports,points,distances,observe

# Only a scalar readout per measurement is usable in this experiment.
# Remove the additive offset analytically since all coefficient sums vanish.
GROUP = list(product(range(3),range(3),range(3),(1,2,3),(-1,0,1)))


def main():
    meta = json.loads((OUT/"invariants.json").read_text())
    report = []
    for seed in SEEDS:
        _,ops = ports(seed)
        _,order,_ = layout(seed,2,ops)
        v, = meta[str(seed)]["cases"]["ring2"]["basis"]
        assert sum(v)==0
        # No adaptation. Include 16 new transverse settings chosen without outcomes.
        line = points(seed*30,2,48,collinear=True)
        novel = points(seed*30+19,2,16)
        block = tuple(np.vstack([u,w]) for u,w in zip(line,novel))
        factors = block[0]
        r = distances(*block[1:],order)
        I = np.array(GROUP)
        sizes = np.prod(factors[None,:,:]**I[:,None,:3],axis=2)
        base = sizes*((r[None,:,:]**(-I[:,3,None,None]))@v+I[:,4,None]*(r@v))
        for world in ("primary","alternate"):
            _,y = observe(seed*30+20,block,order,world)
            for scale in (-2,-1,-.5,.5,1,2):
                q = scale*base
                for fn,model in [("cos",np.cos(q)),("double",np.cos(2*q)),
                                 ("square",np.cos(q)**2),("flat",np.ones_like(q)),
                                 ("absolute",abs(np.sin(q)))]:
                    err = abs(model-y).max(axis=1)
                    for j in np.flatnonzero(err<=1e-9):
                        a,b,c,p,l = GROUP[j]
                        report.append(dict(seed=seed,world=world,scale=scale,readout=fn,m=a,M=b,
                            time=c,p=p,linear=l,max_error=err[j],
                            normalized_force_at_1=scale*(p-l),
                            pure_Q_at_pi=dict(cos=-1,double=1,square=1,flat=1,absolute=0)[fn]))
    save("without_phase.tsv",report)


if __name__=="__main__":
    main()
