"""Unchanged teacher, readout, damping, spectral proposals and validation rule."""
import numpy as np
from revision import (Model, coordinates, head, jacobian, unit, fit, screen)
from discovery import propose, discover
from pilot import problem
from shoulder import protect
from shoulder_bumps import save

CASES = ("distinct", "dominant_variant", "missing_aligned", "wrong", "permuted")


def local(x, y, a, w, steps, projection):
    h, b, r = head(x,y,w)
    for _ in range(steps):
        j = jacobian(x,w,h,b)
        gram = j.T @ j
        gram.flat[::len(gram)+1] += .005*len(x)
        update = np.linalg.solve(gram, j.T @ r.ravel()).reshape(w.T.shape).T
        loss = np.sum(r*r)
        for k in range(10):
            v = projection(a, w + .5**k * update)
            ht, bt, rt = head(x,y,v)
            if np.sum(rt*rt) < loss-1e-12*max(1.,loss):
                w,h,b,r = v,ht,bt,rt
                break
        else:
            break
    return w,b


def direction(a,w):
    return protect(a,w,sphere=True)


def train(x, y, anchors, validation, expansion, projection=direction):
    mean, p, t = coordinates(x)
    z = (x-mean) @ p
    a = unit(t @ anchors)
    w,b = local(z,y,a,a,12 if expansion else 24,projection)
    base = Model(mean,p,w,b)
    if not expansion:
        return base
    bank = unit(t @ propose(x,y,base))
    scores = screen(z,y,w,bank,False)
    scores[(a.T @ bank).max(0)>1-1e-10] = 0
    if scores.max() <= 1e-10:
        return base
    i = int(scores.argmax())
    c = bank[:, i:i+1]
    start = np.column_stack((w,c))
    aa = np.column_stack((a,c))
    ww,bb = local(z,y,aa,projection(aa,start),12,projection)
    trial = Model(mean,p,ww,bb,i,True)
    xv,yv = validation
    diff = ((base.predict(xv)-yv)**2-(trial.predict(xv)-yv)**2).mean(1)
    return trial if diff.mean()>2*diff.std(ddof=1)/np.sqrt(len(diff)) else base


def rows(seed, case, n=768):
    x,y,mu,a,_,alt,effect = problem(seed,case,n)
    args = (x[:n], y[:n], a)
    val = x[n:2*n],y[n:2*n]
    for rule in ("free","fixed","direction","free_add","fixed_add","direction_add"):
        mode = rule.split("_")[0]
        add = rule.endswith("_add")
        if mode == "direction":
            m = train(*args,val,add)
        elif add:
            m = discover(*args,val,mode=mode,conditional=False)
        else:
            m = fit(*args,mode=mode,steps=24)
        pred = m.predict(x[2*n:])
        delta = m.predict(alt)-pred
        aa = unit((x[:n]-m.mean) @ a)
        w = unit((x[:n]-m.mean) @ m.transform @ m.w)
        yield dict(seed=seed,case=case,rule=rule,mse=np.mean((pred-mu[2*n:])**2),
                   skill=1-np.sum((delta-effect)**2)/np.sum(effect**2),
                   crossed=int(w[:,1] @ aa[:,0] > w[:,1] @ aa[:,1]), added=int(m.added))


if __name__ == "__main__":
    save("scores_run.tsv", (r for seed in range(941,951) for c in CASES for r in rows(seed,c)))
