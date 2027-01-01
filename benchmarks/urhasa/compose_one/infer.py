"""Search on stored operations. No generator, target identities or test scorer."""
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations, product
import numpy as np

from san.hasa.red_plenty import (apply_kantorovich_continuous_mixer,
                                  fit_kantorovich_continuous_mixer)
from san.hasa.urhasa.arithmetic import generators
from san.hasa.urhasa.terms import extend, evaluate

from memory import NATIVE, terms, call, save_macro

BASIS = tuple(t for d in (1,2,3) for t in combinations_with_replacement(range(3),d))


def formal(t,lang=NATIVE):
    poly = lang.evaluate(t,*generators(3))
    coeff = dict(poly.terms)
    if any(k not in BASIS or v.denominator!=1 for k,v in coeff.items()):
        raise ArithmeticError('outside polynomial budget')
    return tuple(int(coeff.get(k,0)) for k in BASIS)


def features(points):
    return np.stack([points[:,list(indices)].prod(axis=1) for indices in BASIS],axis=1)


@dataclass
class Search:
    expressions: list
    signatures: np.ndarray
    masses: np.ndarray
    derivations: list
    attempts: int

    def outputs(self,points):
        return features(points) @ self.signatures.T

    def active(self,points):
        predictions = self.outputs(points)
        partitions = [len(np.unique(t)) for t in predictions]
        return int(np.argmax(partitions))


def compose(memory, *, repeat=False, stored_only=False):
    ops = terms(memory)
    prior = np.array(memory['frequency'])
    freq, expr, ways = {},{},{}
    trials = 0

    def offer(body,mass,path):
        nonlocal trials
        trials += 1
        key = formal(body)
        expr.setdefault(key,body)
        freq[key] = freq.get(key,0.) + mass
        ways.setdefault(key,[]).append(path)

    def ports(n):
        return product(range(3),repeat=n) if repeat else permutations(range(3),n)

    # Equal initial mass per call count. No pairing statistics are used.
    for i in range(3):
        offer(i,1/3,[i])
    for i,op in enumerate(ops):
        if op is None:
            continue
        for u,v in ports(2):
            offer(call(op,(u,v)),prior[i]/(9 if repeat else 6),[i,u,v])
        if stored_only:
            continue
        for j,inside in enumerate(ops):
            if inside is None:
                continue
            for x,y,z in ports(3):
                t = call(inside,(x,y))
                for side,args in enumerate(((t,z),(z,t))):
                    offer(call(op,args),prior[i]*prior[j]/(54 if repeat else 12),
                          [i,j,side,x,y,z])
    # Use the numerical catalogue's lexicographic order for summation only.
    # Semantic equality is still computed from exact formal coefficients.
    grid = np.indices((4,)*3).reshape(3,-1).T
    keys = list(expr)
    values = np.asarray(keys) @ features(grid).T
    keys = [keys[i] for i in np.lexsort(values[:,::-1].T)]
    return Search([expr[k] for k in keys],np.array(keys),np.array([freq[k] for k in keys]),
                  [ways[k] for k in keys],trials)


def observe(values,mode):
    if mode=='bit':
        return (values>0).astype(np.int64)
    if mode=='clip':
        return np.clip(values,-128,127)
    if mode!='integer':
        raise ValueError(mode)
    return values


def posteriors(predicted,mass,answer):
    """Rows are mutually isolated one-shot tasks. Empty rows mean abstention."""
    matches = (answer[:,None]==predicted[None,:])
    n = np.maximum(matches.sum(1,keepdims=True),1)
    # Match the reference accumulator at exact reporting boundaries such
    # as confidence >= 0.9. Do not change the threshold or round scores.
    groups = np.unique(predicted,return_inverse=True)[1]
    totals = np.bincount(groups,weights=mass)
    conditional = mass/totals[groups]
    return matches/n,matches*conditional[None,:]


def fit_red(blocks):
    # A row of each block is one possible task. Sum the 2-by-2 Gram matrix
    # of the two residual streams, then present its square root to the mixer.
    # This preserves each group's entire quadratic objective at every alpha.
    rows,groups,objectives = [],[],[]
    for s,records in blocks:
        gram = np.zeros((2,2))
        for flat,pop,truth,weights in records:
            residual = np.stack((flat-truth,pop-truth))
            gram += np.einsum('ijk,ljk,j->il',residual,residual,weights)
        gram /= len(records)
        vals,vectors = np.linalg.eigh(gram)
        assert min(vals)>-1.e-10
        root = np.sqrt(2*np.maximum(vals,0))[:,None]*vectors.T
        assert np.allclose(root.T@root/2,gram)
        rows.extend(root)
        groups.extend([s,s])
        objectives.append(gram.tolist())
    left,right = np.array(rows).T
    mx = fit_kantorovich_continuous_mixer(left,right,np.zeros_like(left),groups=groups)
    return mx,objectives


def mix(mx,flat,pop):
    if flat.shape != pop.shape:
        raise ValueError('paired streams must have identical task and hypothesis axes')
    # SAN returns a vector in C order. Preserve the task boundary.
    return apply_kantorovich_continuous_mixer(mx,flat,pop).reshape(flat.shape)


def promote(term,stored,inputs):
    # Deserialise then treat this as a single callable in two new contexts.
    code,prog = save_macro(term)
    env = extend(NATIVE,prog.definitions)
    node = ('@0',0,1,2)
    context = call(stored,(node,3))
    nested = ('@0',node,3,4)
    return code,tuple(evaluate(t,inputs.T,env) for t in (node,context,nested))
