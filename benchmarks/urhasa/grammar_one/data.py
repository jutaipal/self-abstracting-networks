"""Sealed task generator. Only fit_inputs and the raw arrays cross the fit boundary."""
from itertools import combinations, product
import numpy as np

CAL = tuple(range(85101,85105))
TEST = tuple(range(85105,85113))


def banks():
    rng = np.random.default_rng(85100)
    pool = [(a,b) for a,b in combinations(range(-8,9),2) if a*b and a!=-b]
    rng.shuffle(pool)
    for s in CAL+TEST:
        pair = np.array([pool.pop() for _ in range(4)])
        for row in pair:
            rng.shuffle(row)
        yield s,np.column_stack([pair,np.ones(4,dtype=int)])*rng.choice([-1,1],(4,1))


def laws(s):
    rng = np.random.default_rng([s,12])
    leaf = [list(map(int,rng.choice(3,2,replace=False))) for _ in range(4)]
    children = list(map(int,rng.permutation(4)))
    offsets = list(map(int,rng.permutation(4)))
    split = set(map(int,rng.choice(4,2,replace=False)))
    start = list(map(int,rng.integers(2,size=4)))
    worlds = []
    for w in (0,1):
        rules = []
        for i in range(4):
            slots = [list(leaf[i]),list(leaf[i])]
            for j in (0,1):
                side = (start[i]+w+(j if i in split else 0))%2
                slots[side].append('u'+str(children[(offsets[i]+2*w+j)%4]))
            rules.append(slots)
        worlds.append(rules)
    return worlds


def legal(rules,count):
    def emit(token,n):
        if type(token) is int:
            return [token] if n==0 else []
        if n<1:
            return []
        left,right = rules[int(token[1:])]
        result = []
        for k in range(n):
            for a,b in product(left,right):
                result.extend((token,i,j) for i,j in product(emit(a,k),emit(b,n-1-k)))
        return result
    return [x for i in range(len(rules)) for x in emit('u'+str(i),count)]


def evaluate(abc,tree,x):
    if type(tree) is int:
        return x[:,tree]
    name,l,r = tree
    a,b,c = abc[int(name[1:])]
    left,right = evaluate(abc,l,x),evaluate(abc,r,x)
    return a*left+b*right+c*left*right


def oracle(abc,trees,x):
    return np.stack([evaluate(abc,t,x) for t in trees])


def fit_inputs(s,abc):
    rng = np.random.default_rng([s,13])
    source = []
    for a,b,c in abc:
        x,y = rng.uniform(-3,3,size=(2,1536))
        source.append((np.column_stack((x,y)),a*x+b*y+c*x*y))
    return source


def history_design(s,w,n_short,n_total):
    """Draw coordinates and a training split without evaluating any operation."""
    rng = np.random.default_rng([s,w,14])
    keep = set(map(int,rng.choice(np.arange(n_short,n_total),min(32,n_total-n_short),replace=False)))
    order = rng.permutation(n_total)
    thin = np.array([i<n_short or i in keep for i in order])
    cube = np.indices((19,)*3).reshape(3,-1).T-9
    exterior = cube[abs(cube).max(axis=1)>5]
    x = exterior[rng.choice(len(exterior),64,replace=False)]
    return x,order,thin


def past(s,w,abc):
    rules = laws(s)[w]
    short = legal(rules,1)
    train = short+legal(rules,2)
    x,order,thin = history_design(s,w,len(short),len(train))
    cases = [train[i] for i in order]
    y = oracle(abc,cases,x)
    return x,y,thin,cases


def pools(s,w):
    rng = np.random.default_rng([s,w,15])
    universe = np.indices((11,)*3).reshape(3,-1).T-5
    return universe[rng.choice(len(universe),(8,64),replace=False)]


def shape(tree):
    if type(tree) is int:
        return 'x'
    return '('+shape(tree[1])+shape(tree[2])+')'
