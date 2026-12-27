"""Post hoc ablation. Compress immediately, allowing no gradient steps at rank two."""
import csv
import numpy as np
import fog_escape as f


def evaluate(seed,condition):
    w,check,test,inside,y,truth = f.world(seed,condition)
    target = np.where(w>0,y,0.)
    rng = np.random.default_rng([seed,731])
    u,v = [rng.normal(0,.12,(len(w),1)) for _ in range(2)]
    def advance(a,b,steps):
        for _ in range(steps):
            g = w*(target-a@b.T)
            a,b = a+.18*(g@b-f.p.L*a),b+.18*(g.T@a-f.p.L*b)
        return a,b
    u,v = advance(u,v,f.FORK)
    # Consume the same restart draws as the primary trial.
    f.edit('restart',u,v,w,target,rng)
    rows = []
    for name in ('gd','random_extra','plumber_extra'):
        if name=='gd':
            a,b = u,v
        else:
            x,z,_ = f.edit(name,u,v,w,target,rng)
            a,b = f.compress(x,z)
        prev = f.FORK
        for step in (f.FORK,f.FORK+f.TRIAL,f.END):
            a,b = advance(a,b,step-prev)
            prev = step
            pred = a@b.T
            cross = test & ~inside
            values = [np.mean((pred[check]-y[check])**2),
                      np.sqrt(np.mean((pred[cross]-truth[cross])**2)),
                      np.mean(pred[cross]*truth[cross]<=0)]
            rows.append([seed,condition,step,name,*[f'{x:.10g}' for x in values]])
    return rows


if __name__=='__main__':
    with open('fog_immediate.tsv','w') as h:
        out = csv.writer(h,delimiter='\t',lineterminator='\n')
        out.writerow('seed condition step arm validation cross wrong'.split())
        for kind in ('shared','scramble'):
            for seed in range(f.FIRST,f.FIRST+f.COUNT):
                out.writerows(evaluate(seed,kind))
