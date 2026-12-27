"""Distinguish a candidate's leading change from the rest of the update."""
import numpy as np
from component import candidates, predict, calibrate, write_batch, masks, STEPS, world


def split_scale(base, raw, check, y):
    d = raw-base
    u,s,h = np.linalg.svd(d,full_matrices=False)
    top = s[0]*np.outer(u[:,0],h[0])
    rest = d-top
    # Constrained least squares on the rectangle. Test the interior and all sides.
    x = np.column_stack([top[check],rest[check]])
    r = y[check]-base[check]
    points = [np.linalg.lstsq(x,r,rcond=None)[0].clip(0,1)]
    for i in (0,1):
        j = 1-i
        for fixed in (0.,1.):
            p = np.zeros(2)
            p[i] = fixed
            p[j] = np.clip(x[:,j]@(r-fixed*x[:,i])/max(1e-15,x[:,j]@x[:,j]),0,1)
            points.append(p)
    a,b = min(points,key=lambda p: np.linalg.norm(r-x@p))
    return a*top,b*rest


def adjust(base, raw, check, y, order):
    top,rest = split_scale(base,raw,check,y)
    anchor = base+rest
    # After fitting the two coefficients, validate the dominant pattern by endpoint.
    local = calibrate(anchor,anchor+top,check,y,order)
    return dict(split=anchor+top, split_local=local['local'],
                split_matched=local['matched'], split_scrambled=local['scrambled'])


def evaluate(spec, poison=False):
    seed,kind = spec
    y,train,check,test,truth,block,bank,wrong,_,rng,source = world(seed,512,kind)
    perm = np.random.default_rng([8801,seed])
    order = perm.permutation(N),perm.permutation(N)
    if poison:
        y[test] = np.nan
    check_y = np.where(check,y,0.)
    regions = masks(test,block,source)
    records = []
    for t,pred,template,fork in candidates(np.where(train,y,0.),train,bank,wrong,rng):
        base,svd,raw,shuffled,init = pred
        prior = predict(pred,template,fork,check,check_y,order)
        out = {k: prior[k] for k in ['base','pull','strict','global_scale','local','matched','svd']}
        out.update(adjust(base,raw,check,check_y,order))
        for label, model in [('svd',svd),('wrong',shuffled),('init',init)]:
            out[label+'_split_local'] = adjust(base,model,check,check_y,order)['split_local']
        errors = np.stack(list(out.values()))-truth
        assert np.isfinite(errors).all()
        vals = [np.sqrt((errors[:,m]**2).mean(1)) if m.any()
                else np.full(len(out), np.nan) for m in regions]
        for name, row in zip(out,zip(*vals)):
            records.append((seed,t,name,*('%.8g'%v if np.isfinite(v) else 'NA' for v in row)))
    return records


if __name__ == '__main__':
    write_batch('separated',75101,32,evaluate,['weak','signal','null','perm'])
