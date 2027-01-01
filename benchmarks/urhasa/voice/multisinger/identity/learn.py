"""Leave one voice out. Only names() and the labelled baseline use transcript anchors."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import pdist, cdist

from san.hasa.urhasa import UrHASA
from .whole import BANKS, load, save, features, HERE


def stack(records):
    return tuple(np.stack(s) for s in zip(*records))


def views(records,scale):
    a,t,d,b = [x/s for x,s in zip(stack(records),scale)]
    return np.c_[.35*a,t,d,b],np.c_[.3*a,1.15*t,.90*d,b]


def discover(x,y):
    # Paired weightings are dependent sensitivity perturbations. They do not
    # provide independent confirmation. The support floor limits matched arity.
    leaves,trace = [],[]
    def visit(ix):
        fit = UrHASA.primitives(x[ix],y[ix],minimum=max(2,(len(ix)+6)//7),floor=.10)
        info = dict(members=ix.tolist(),curve=fit.curve)
        trace.append(info)
        if len(fit.left)==1:
            info['leaf'] = len(leaves)
            leaves.append(ix)
            return (len(leaves)-1,None)
        return fit,[visit(ix[np.array(fit.groups)==j]) for j in range(len(fit.left))]
    tree = visit(np.arange(len(x)))
    return tree,leaves,trace


def names(leaves,labels):
    anchors = []
    for ix in leaves:
        counts = Counter(labels[j] for j in ix)
        top = [k for k in counts if counts[k]==max(counts.values())]
        anchors.append(top[0] if len(top)==1 else '?')
    return anchors


def classify(tree,x,y):
    model,children = tree
    if children is None:
        return model
    k=model.assign(x,y)
    return None if k is None else classify(children[k],x,y)


class Model:
    def __init__(self,records,anchors):
        self.scales = [max(1.e-8,float(np.median(pdist(x)))) for x in stack(records)]
        self.x,y = views(records,self.scales)
        self.tree,leaves,self.trace = discover(self.x,y)
        self.symbol = names(leaves,anchors)
        self.labels = sorted(set(anchors))
        self.by = [np.flatnonzero(np.array(anchors)==k) for k in self.labels]
        self.centres = np.stack([self.x[ix].mean(0) for ix in self.by])
        self.pooled = np.stack([a.mean(0) for a in
                                [stack(records)[0][ix] for ix in self.by]])

    def predict(self,record):
        x,y = views([record],self.scales)
        leaf = classify(self.tree,x[0],y[0])
        return dict(leaf=leaf,induced='?' if leaf is None else self.symbol[leaf],
                    labelled=self.labels[int(cdist(x,self.centres).argmin())],
                    pooled=self.labels[int(cdist(record[0][None],self.pooled).argmin())])


def observe(pcm):
    try:
        return features(pcm)
    except ValueError as e:
        if str(e)!='missing interior changes':
            raise
        # A real absence of eligible windows is a measured outcome.
        return None,np.array([],dtype=int)


def predict_observation(model,record):
    if record is None:
        return dict(leaf=None,induced='?',labelled='?',pooled='?')
    return model.predict(record)


def trials(rows,waves):
    extracted = [observe(y) for y in waves]
    for b in BANKS:
        train=[i for i,r in enumerate(rows) if r['bank']!=b and extracted[i][0] is not None]
        test=[i for i,r in enumerate(rows) if r['bank']==b]
        if not test or set(rows[i]['repo'] for i in train)&set(rows[i]['repo'] for i in test):
            raise ValueError('shared source')
        model = Model([extracted[i][0] for i in train],[rows[i]['c'] for i in train])
        yield b,train,test,model,extracted


def evaluate(truth,pred):
    labels = sorted(set(truth))
    perm = np.array(list(permutations(labels)))
    counts = (perm[:,[labels.index(k) for k in truth]]==np.array(pred)[None]).sum(1)
    return dict(hits=int(counts[0]),abstain=pred.count('?'),n=len(truth),
                rank=int(np.sum(counts>=counts[0])),permutations=len(perm),
                null=np.bincount(counts).tolist())


def run(root,out):
    rows,waves = load(root)
    results = {}
    for b,train,test,model,z in trials(rows,waves):
        blind=[predict_observation(model,z[i][0]) for i in test]
        truth=[rows[i]['c'] for i in test]
        scores={k:evaluate(truth,[p[k] for p in blind]) for k in ['induced','labelled','pooled']}
        results[b]=dict(no_events=[rows[i]['local'] for i in range(len(rows)) if z[i][0] is None],train=[rows[i]['local'] for i in train],
            test=[rows[i]['local'] for i in test],scales=model.scales,names=model.symbol,
            trace=model.trace,predictions=blind,scores=scores,events=[z[i][1].tolist() for i in test])
        print(b,model.symbol,[(k,s['hits'],s['abstain'],s['rank']) for k,s in scores.items()])
    save(out/'recognition.json',results)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
