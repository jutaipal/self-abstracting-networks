"""Finite synthetic symbol model. No score, audio or external data."""
from itertools import combinations, product
import csv
import math
import numpy as np

Q = 4
WIDTH = 4
NVAL = 128
SEEDS = range(32100, 32356)
TRUE = np.array([1, -1, -1, 1])
TUPLES = np.array(list(product(range(Q), repeat=4)))
ZERO = TUPLES @ TRUE % Q == 0
PARITIES = np.array([(*s, 1) for s in product((-1, 0, 1), repeat=3)])


def blocks():
    # Every length-8 input under the independent law and every structured input.
    null = np.indices([Q]*(2*WIDTH), dtype=np.int16).reshape(2*WIDTH, -1).T
    data = np.repeat(TUPLES, Q, axis=0)
    shifts = np.tile(np.arange(Q), len(TUPLES))
    data = np.column_stack([data, (data+shifts[:, None]) % Q])
    for length in range(1, 2*WIDTH+1):
        distances = []
        for start in range(2*WIDTH-length+1):
            def hist(x):
                i = x[:, start:start+length] @ Q**np.arange(length)
                return np.bincount(i, minlength=Q**length)/len(x)
            distances.append(.5*abs(hist(null)-hist(data)).sum())
        assert min(distances) == max(distances) == 1-Q**(-max(length-WIDTH-1, 0))
        print('window', length, 'number_of_starts', len(distances), 'TV', max(distances))
    assert int(ZERO.sum()) == 64
    for k in range(1, 4):
        for cols in combinations(range(4), k):
            counts = np.bincount(TUPLES[ZERO][:, cols] @ Q**np.arange(k))
            assert len(counts) == Q**k and np.all(counts == 64//Q**k)
    print('upper: all 14 nonempty proper coordinate marginals uniform, 64/256 full tuples legal')


def law(rho):
    return rho*ZERO/ZERO.sum()+(1-rho)/len(ZERO)


def exact():
    blocks()
    full = PARITIES[np.all(PARITIES!=0, axis=1)]
    # Every possible full rule preserves all triples, including an incorrect rule.
    for a in full:
        good = (TUPLES @ a) % Q == 0
        for cols in combinations(range(4), 3):
            count = np.bincount(TUPLES[good][:, cols] @ Q**np.arange(3))
            assert len(count) == 64 and np.all(count == 1)
    for rho in [0, .25, 1]:
        p = law(rho)
        nz = p>0
        bits = p[nz] @ np.log2(p[nz]*len(p))
        tv = .5*abs(p-law(0)).sum()
        assert np.isclose(tv, rho*.75)
        print('upper rho',rho,'Bayes balanced accuracy',.5*(1+tv),'ideal gain bits',round(bits,8))


def sample(rng, n, rho):
    x = rng.integers(0,Q,size=(n,4))
    link = rng.random(n)<rho
    x[link,3] = (x[link,1]+x[link,2]-x[link,0]) % Q
    return x


def search(family, train, val):
    # One zero-residue event per signed rule. Null probability 1/4.
    # The fourth offset has coefficient +1. All rules are therefore normalised
    # conditional distributions for the fourth given the earlier observations.
    full = np.all(PARITIES!=0,axis=1)
    rules = PARITIES[full if family=='four' else ~full]
    hits = ((train @ rules.T) % Q == 0).sum(axis=0)
    n = len(train)
    fitted = (hits+.5)/(n+1)
    yes = np.log2(4*fitted)
    no = np.log2(4*(1-fitted)/3)
    winner = int(np.argmax(hits*yes+(n-hits)*no))
    a = rules[winner]
    count = int(np.sum((val @ a)%Q == 0))
    savings = count*yes[winner]+(len(val)-count)*no[winner]
    charge = math.ceil(math.log2(len(rules)))+math.ceil(math.log2(n+1))
    # One adoption bit in both messages cancels. Rule family and n are fixed.
    return a, int(hits[winner]), count, savings, charge


def trial(seed, rho, n, family):
    # Train and validation streams do not overlap. All arms use paired samples.
    train = sample(np.random.default_rng([seed,n,0]),n,rho)
    val = sample(np.random.default_rng([seed,n,1]),NVAL,rho)
    a, hits, val_hits, savings, charge = search(family,train,val)
    accept = savings > charge
    identified = bool(rho>0 and np.array_equal(a,TRUE))
    z = law(rho) @ ((TUPLES @ a)%Q == 0)
    phat = (hits+.5)/(n+1) if accept else .25
    gain = z*math.log2(4*phat)+(1-z)*math.log2(4*(1-phat)/3)
    assert gain <= 2+1e-12
    if family=='short' or not rho:
        assert abs(z-.25)<1e-12 and gain<=1e-12
    if accept and family=='four':
        pred = np.where((TUPLES @ a)%Q==0, phat, (1-phat)/3)/64
        for dim in range(4):
            assert np.allclose(pred.reshape((4,)*4).sum(axis=dim),1/64)
    return [seed,n,rho,family,*a,hits,val_hits,round(savings,8),charge,
            int(identified),int(accept),int(accept and identified),round(gain,9)]


def pilot():
    with open('raw.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('seed n rho family a b c d train_hits val_hits val_bits charge identified accepted correct gain'.split())
        print('n rho family proposed_true accepted accepted_true negative_gain mean_heldout_population_bits_saved_per_tuple')
        for n,rho,family in product([32,256],[0.,.25,1.],['short','four']):
            rows = [trial(seed,rho,n,family) for seed in SEEDS]
            writer.writerows(rows)
            ids, acc, ok, gain = np.array([row[-4:] for row in rows]).T
            print(n,rho,family,int(sum(ids)),int(sum(acc)),int(sum(ok)),int(sum(gain<0)),round(gain.mean(),8))


if __name__=='__main__':
    exact()
    pilot()
