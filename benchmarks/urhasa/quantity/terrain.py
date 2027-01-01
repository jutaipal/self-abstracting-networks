"""Scorer's private grammar. Learners receive a list of tuples and answer IDs."""
from itertools import combinations_with_replacement, product
from hashlib import sha256

import numpy as np

SEEDS = tuple(range(86401, 86407))
SEEN = ('A','B','C','D','EA','FD')
ASK = SEEN + ('EB','FC','EEA','FFD')
PAIRS = {'direct': ((0,1),(2,3)), 'grounded': ((0,4),(3,5)),
         'novel': ((1,6),(2,7)), 'double': ((4,8),(5,9))}
PANELS = ('familiar','new20','new36','far36')
TRAIN_LENGTHS = (16,20,24)
VOCAB = 9


def grammar(seed):
    rng = np.random.default_rng(seed)
    tok = dict(zip('XYZABCDEF', map(int, rng.permutation(VOCAB))))
    labels = tuple(map(int, rng.permutation(3)))  # X, Y, tie
    return tok, labels


def profiles(panel):
    pairs = lambda a,b: tuple(combinations_with_replacement(range(a,b+1),2))
    valid = ((1,4),(3,4),(5,5))
    familiar = ((2,2),(2,6),(4,5))
    train = tuple(p for p in pairs(1,6) if p not in valid + familiar)
    if panel in ('train','valid','familiar'):
        return product(TRAIN_LENGTHS, dict(train=train, valid=valid, familiar=familiar)[panel])
    return product([20 if panel == 'new20' else 36],
                   pairs(11,17) if panel == 'far36' else pairs(7,10))


def lists(seed, panel):
    rng = np.random.default_rng([seed, ('train','valid',*PANELS).index(panel), 103])
    out = []
    for n,(x,y) in profiles(panel):
        used = set()
        for _ in range(2 if panel == 'train' else 4):
            for _ in range(1000):
                a = tuple(map(int, rng.permutation([0]*x+[1]*y+[2]*(n-x-y))))
                b = tuple(1-v if v<2 else 2 for v in a)
                if min(a,b,a[::-1],b[::-1]) not in used:
                    used.add(min(a,b,a[::-1],b[::-1]))
                    out.extend((a,b))
                    break
            else:
                raise RuntimeError("insufficient distinct layouts")
    return out


def direction(q, counter=False):
    # Counterworld memorises the training compounds and ignores other prefixes.
    return (1 if q[-1] in 'AC' else -1) * (
        1 if counter and q not in SEEN else (-1)**(len(q)-1))


def rows(seed, panel, world='true', reverse=False):
    tok, labels = grammar(seed)
    data = lists(seed,panel)
    if reverse:
        data = [a[::-1] for a in data]
    asks = SEEN if panel in ('train','valid') else ASK
    payload = tuple(tok[x] for x in 'XYZ')
    gaps = np.array([a.count(0)-a.count(1) for a in data])
    signs = np.sign(gaps)
    if world == 'first':
        signs = np.array([(1,-1,0)[a[0]] for a in data])
    elif world == 'null':
        assert panel in ('train','valid')
        rng = np.random.default_rng([seed,int(panel=='train'),937])
        signs = rng.permutation(signs.reshape(-1,2),axis=0).ravel()
    elif world not in ('true','counter'):
        raise ValueError(world)
    x, y = [], []
    for a,s in zip(data,signs):
        suffix = tuple(payload[i] for i in a)
        for q in asks:
            x.append(tuple(tok[i] for i in q)+suffix)
            r = direction(q,world=='counter')*s
            y.append(labels[0 if r>0 else 1 if r<0 else 2])
    return x, np.array(y), gaps


def audit(seed):
    split = {}
    for panel in ('train','valid',*PANELS):
        data = lists(seed,panel)
        orbits = {min(a,b,a[::-1],b[::-1]) for a,b in zip(data[::2],data[1::2])}
        triples = {(len(a), *sorted((a.count(0),a.count(1)))) for a in data}
        x,y,_ = rows(seed,panel)
        assert len(data)==2*len(orbits) and len(set(x))==len(x)
        assert all(not (orbits & o or triples & t or set(x) & xx)
                   for o,t,xx in split.values())
        split[panel] = orbits,triples,set(x)
    return {p: [len(i) for i in v] for p,v in split.items()}


def digest(x,y):
    return sha256(b''.join(bytes([len(a),*a,int(b)]) for a,b in zip(x,y))).hexdigest()
