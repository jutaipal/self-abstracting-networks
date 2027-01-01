"""Hidden environments and numerical assay. Never imported by design or freeze."""
from collections import Counter
import numpy as np
import data
from benchmarks.urhasa.compose_one.compare import average
from .design import identify,responses


def languages(cat,s,w):
    rules = data.laws(s)[w]
    short = data.legal(rules,1)+data.legal(rules,2)
    long = data.legal(rules,3)
    group = {}
    for t in long:
        if isinstance(t[1],tuple) and isinstance(t[2],tuple):
            group.setdefault(t[0],[]).append(t)
    assert len(group)==2
    def mask(trees):
        z = np.zeros(len(cat.trees),bool)
        z[[cat.index[t] for t in trees]] = True
        return z
    free = mask(short+long)
    denied = [mask(ts) for name,ts in sorted(group.items())]
    return dict(free=free,joint=free&~(denied[0]|denied[1]),
                partial0=free&~denied[0],partial1=free&~denied[1])


def sensor(abc,t,x,permitted):
    y = int(data.evaluate(abc,t,x)[0])
    # Three alternative silent failure mechanisms, never three replies to one question.
    return [y]*3 if permitted else [0]+[int(data.evaluate(abc,a,x)[0]) for a in t[1:]]


def probabilities(y,other,shared,valid,label):
    # Integrate random selection exactly, including all three possible sensors.
    answer = np.where(valid[None,:,None],y[:,:,None],other)
    match = y[:,:,None]==answer
    possible = np.where(shared[None,:,None],match,
                        (other[:,:,:,None]==answer[:,:,None,:]).any(axis=2))
    a,b = (match,possible) if label=='free' else (possible,match)
    return dict(correct=float((a&~b).mean()),wrong=float((b&~a).mean()),
                ambiguous=float((a&b).mean()),unsupported=float((~a&~b).mean()))


def metrics(replies,truth):
    c = Counter(replies)
    return dict(correct=c[truth]/len(replies),wrong=c['joint' if truth=='free' else 'free']/len(replies),
                ambiguous=c['ambiguous']/len(replies),unsupported=c['unsupported']/len(replies))


def transfer(chosen,true,cat,plan):
    # Score all other syntaxes, including extras, separately from regime inference.
    consider = (cat.sizes==3)&(cat.codes!=plan['function'])
    yes,actual = (chosen>0)&consider,true&consider
    return dict(exact=bool(np.array_equal(yes,actual)),extra=int((yes&~actual).sum()),
                missing=int((~yes&actual).sum()),recall=float(yes[actual].mean()),
                precision=float(actual[yes].mean()),total=int(actual.sum()))


def assay(cat,abc,hyp,known,pool,plan,truth):
    assert plan['status']=='ask'
    j = plan['index']
    x = np.array([plan['input']])
    t = cat.trees[j]
    free,tied = hyp.values()
    possible = np.flatnonzero((free>0)&~np.isin(cat.codes,known))
    y,other = responses(cat,possible,pool)
    # Independent evaluator checks every possible intervention, even illegal ones.
    trees = [cat.trees[k] for k in possible]
    assert np.array_equal(y.T,data.oracle(abc,trees,pool))
    for a in (1,2):
        assert np.array_equal(other[:,:,a].T,data.oracle(abc,[e[a] for e in trees],pool))
    shared = tied[possible]>0
    k = int(np.flatnonzero(possible==j)[0])
    r = plan['row']
    assert y[r,k]==plan['free'] and other[r,k].tolist()==plan['blocked'] and not shared[k]
    simple = int(np.flatnonzero(~shared)[0])
    def infer(z):
        return identify(plan['free'],False,plan['blocked'],z)
    result = {}
    for name,true in truth.items():
        answers = sensor(abc,t,x,true[j])
        guesses = list(map(infer,answers))
        # For downstream evaluation use the predeclared zero sensor.
        # Other sensors are checked to give the same decision on the chosen request.
        assert len(set(guesses))==1
        action = guesses[0]
        assert action in hyp
        scores = dict(responses=answers,choices=guesses,permitted=bool(true[j]),
                      transfer=transfer(hyp[action],true,cat,plan))
        if name in ('free','joint'):
            counter = 'joint' if name=='free' else 'free'
            swapped = sensor(abc,t,x,truth[counter][j])
            # A repeat is a demonstrated one- or two-call computation.
            old = np.flatnonzero((free>0)&(tied>0)&(cat.sizes==1)&np.isin(cat.codes,known)&true)[0]
            expected = int(cat.predict(x,[cat.codes[old]])[0,0])
            def rate(rows,cols):
                return probabilities(y[rows,cols],other[rows,cols],shared[cols],true[possible][cols],name)
            scores['methods'] = dict(active=metrics(guesses,name),
                swapped=metrics(list(map(infer,swapped)),name),
                random=rate(slice(None),slice(None)),same_tree=rate(slice(None),slice(k,k+1)),
                first=rate(slice(0,1),slice(simple,simple+1)),
                repeat=metrics([identify(expected,True,[],z) for z in
                                sensor(abc,cat.trees[old],x,True)],name))
        result[name] = scores
    return result
