"""Private generator and evaluator conventions. Only opaque pairs reach learners."""
from itertools import product
import hashlib

import numpy as np

SEEDS = tuple(range(91031,91037))
SEEN = ('U','V','A','B','C','D','EA','FD')
ASK = SEEN+('EU','FV','EB','FC','EEA','FFD','EEU','FFV')
PANELS = ('layout','new20','new36','far36')
PAYLOAD = 'XYZ'


def code(seed,radix=2):
    rng = np.random.default_rng([seed,radix,81])
    tokens = dict(zip('XYZUVABCDEF', map(int,rng.permutation(11))))
    ids = list(map(int,rng.permutation(radix+3)))
    return tokens,ids[:radix],ids[radix:],bool(seed%2)


def spell(n,digits,backward):
    word = []
    while True:
        n,i = divmod(n,len(digits))
        word.append(digits[i])
        if n==0:
            return tuple(word if backward else reversed(word))


def target(q,a,b,digits,labels,backward,ignore_num_prefix=False):
    if len(q)%2==0 and not (ignore_num_prefix and q[-1] in 'UV'):
        a,b = b,a
    if q[-1] in 'UV':
        return spell(a if q[-1]=='U' else b,digits,backward)
    if q[-1] in 'BD':
        a,b = b,a
    return (labels[0 if a>b else 1 if b>a else 2],)


def swap(x):
    return x.translate(str.maketrans('XY','YX'))


def orbit(x):
    return min(x,x[::-1],swap(x),swap(x)[::-1])


def lists(seed,panel,radix=2):
    cap = {2:6,3:8}[radix]
    rng = np.random.default_rng([seed,radix,('train','valid',*PANELS).index(panel)])
    data = set()
    def add(word):
        data.update((word,swap(word)))
    if panel=='train':
        for i,j in product(range(cap+1),repeat=2):
            add('X'*i+'Y'*j)
        for i in range(cap+1):
            add('X'*i+'Z')
    lo,hi,n,reps = {
        'train':(0,cap,20,1),'valid':(0,cap,18,1),'layout':(0,cap,19,1),
        'new20':(cap+1,10,20,4),'new36':(cap+1,10,36,4),
        'far36':(11,17,36,4)}[panel]
    for i in range(lo,hi+1):
        for j in range(i,hi+1):
            used = set()
            for _ in range(reps):
                for _ in range(200):
                    a = ''.join(rng.permutation(list('X'*i+'Y'*j+'Z'*(n-i-j))))
                    if orbit(a) not in used:
                        used.add(orbit(a))
                        add(a)
                        break
                else:
                    raise ValueError('layout exhaustion')
    return sorted(data)


def dataset(seed,panel,radix=2,world='true'):
    tok,digits,labels,backward = code(seed,radix)
    data = lists(seed,panel,radix)
    qs = SEEN if panel in ('train','valid') else ASK
    pairs = []
    for raw in data:
        i,j = raw.count('X'),raw.count('Y')
        for q in qs:
            if world=='only' and q[-1] in 'UV':
                continue
            x = tuple(tok[t] for t in q+raw)
            y = target(q,i,j,digits,labels,backward,world=='counter')
            pairs.append((x,y))
    if world=='null':
        # Shuffle whole exchange orbits of the same size. All questions move
        # together, with random within-pair orientation and no broken twins.
        rng = np.random.default_rng([seed,radix,197])
        dict0 = dict(pairs)
        ans = dict0.copy()
        for size in (1,2):
            groups = [sorted({a,swap(a)}) for a in data
                      if a<=swap(a) and len({a,swap(a)})==size]
            for u,k in zip(groups,rng.permutation(len(groups))):
                for w,z in zip(u,rng.permutation(groups[k])):
                    for q in qs:
                        ans[tuple(tok[t] for t in q+w)] = dict0[tuple(tok[t] for t in q+z)]
        pairs = list(ans.items())
    return pairs


def digest(pairs):
    return hashlib.sha256(repr(sorted(pairs)).encode()).hexdigest()


def audit(seed,radix):
    used = []
    for p in ('train','valid',*PANELS):
        data = lists(seed,p,radix)
        sets = (set(a for a,b in dataset(seed,p,radix)),set(map(orbit,data)),
                {(len(a),*sorted([a.count('X'),a.count('Y')])) for a in data})
        assert len(sets[0])==len(data)*(len(SEEN) if p in ('train','valid') else len(ASK))
        assert all(all(u.isdisjoint(v) for u,v in zip(sets,t)) for t in used)
        used.append(sets)
    return {p:list(map(len,t)) for p,t in zip(('train','valid',*PANELS),used)}


def answer_extra(seed,r,words):
    tok,digits,labels,backward = code(seed,r)
    rows = []
    for w in sorted(set(words)):
        for q in SEEN:
            x = tuple(tok[t] for t in q)+w
            y = target(q,w.count(tok['X']),w.count(tok['Y']),digits,labels,backward)
            rows.append((x,y))
    return rows
