"""Learn two closures from positive history and design a one-scalar test.

Only a fitted urH-ASA catalogue, observed short parses and input pool enter here.
No generator, permission list, branch label or hidden response.
"""
import numpy as np


def signatures(t):
    """Record child arities jointly, for each symbol and all depths."""
    if isinstance(t,int):
        return
    yield t[0],tuple(0 if isinstance(s,int) else len(s)-1 for s in t[1:])
    for s in t[1:]:
        yield from signatures(s)


def hypotheses(cat,grammar,history):
    cells = set(pair for t in history for pair in signatures(t))
    free,_ = cat.grammar(grammar)
    tied = free.copy()
    for j in np.flatnonzero(free):
        if not cells.issuperset(signatures(cat.trees[j])):
            tied[j] = 0.
    known = np.unique([cat.by_term[t] for t in history])
    return free,tied,known


def responses(cat,idx,points):
    """Independent prediction and possible sensor values after inhibition."""
    args = np.array([[cat.by_term[s] for s in cat.trees[j][1:]] for j in idx])
    y = cat.predict(points,cat.codes[idx])
    children = cat.predict(points,args.ravel()).reshape(*y.shape,-1)
    return y,np.concatenate([np.zeros((*y.shape,1),dtype=y.dtype),children],axis=-1)


def design(cat,free,tied,known,points):
    eligible = np.flatnonzero((free>0)&~np.isin(cat.codes,known))
    novel = eligible[tied[eligible]==0]
    if not len(novel):
        return dict(status='no disagreement')
    y,other = responses(cat,novel,points)
    margin = np.min(np.abs(y[:,:,None]-other),axis=2)
    diagnostic = ~np.isin(cat.codes[novel],cat.codes[tied>0])
    # Prefer unaliased witnesses whenever they offer strict separation.
    if np.any((margin>0)&diagnostic[None,:]):
        margin[:,~diagnostic] = -1
    i,k = np.unravel_index(margin.argmax(),margin.shape)
    j = int(novel[k])
    if margin[i,k]<=0:
        return dict(status='no separation')
    return dict(status='ask',index=j,term=cat.trees[j],function=int(cat.codes[j]),
                input=points[i].tolist(),row=int(i),free=int(y[i,k]),blocked=other[i,k].tolist(),
                margin=int(margin[i,k]),unaliased=bool(diagnostic[k]),
                candidates=len(eligible),disagreements=len(novel))


def identify(free,allowed,blocked,answer):
    # A positive answer selects the corresponding hypothesis only when the
    # competing hypothesis could not return the very same integer.
    a = free==answer
    b = a if allowed else answer in blocked
    if a and b:
        return 'ambiguous'
    if a:
        return 'free'
    if b:
        return 'joint'
    return 'unsupported'


def distribution(cat,weights):
    return np.bincount(cat.codes,weights=weights,minlength=cat.count)


def separate(output,priors):
    """Maximise TV of the two answer distributions for an unknown function."""
    probs = np.array([p/p.sum() for p in priors])
    distances = []
    for y in output:
        group = np.unique(y,return_inverse=True)[1].ravel()
        distances.append(.5*np.abs(np.bincount(group,weights=probs[0]-probs[1])).sum())
    return int(np.argmax(distances))
