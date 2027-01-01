"""Conditional re-centering inside each branch of the inferred acoustic hierarchy."""
import json
from pathlib import Path
import sys
import numpy as np
from .bank import SEED, HERE, split, load, reference
from .discover import encode, names, accuracy, UrHASA
from .burst import measure


def center(a, panel):
    z = a.copy()
    for p in set(panel):
        z[panel==p] -= a[panel==p].mean(0)
    return z


def hierarchy(views, train, block):
    # Re-estimate the common background in each inferred family.
    nodes, leaves = [], []
    def visit(ix):
        z = [center(v[ix],block[ix]) for v in views]
        model = UrHASA.primitives(*z, minimum=4, floor=.12)
        entry = dict(rows=ix.tolist(), curve=model.curve)
        nodes.append(entry)
        if len(model.left)==1:
            entry['leaf'] = len(leaves)
            leaves.append(ix)
            return (entry['leaf'],None)
        children = [visit(ix[np.array(model.groups)==k]) for k in range(len(model.left))]
        return model, children
    root = visit(train)
    def predict(ix, node, out):
        model, children = node
        if children is None:
            out[ix] = model
            return
        if not len(ix):
            return
        a,b = [center(v[ix],block[ix]) for v in views]
        pred = np.array([model.assign(x,y) for x,y in zip(a,b)])
        for k,child in enumerate(children):
            predict(ix[pred==k], child, out)
    # Panels are never split between fit and evaluation.
    out = np.full(len(block),-1, dtype=int)
    for j,ix in enumerate(leaves):
        out[ix] = j
    predict(np.setdiff1d(np.arange(len(out)),train),root,out)
    return nodes,leaves,out


def views(data,burst,weight):
    a,t,k = data['global_only'],data['trajectory'],data['kmers']
    return np.c_[a,k,t,weight*burst], np.c_[a,k,1.5*t,weight*burst]


def run(items, audio):
    train = np.array([i for i,r in enumerate(items) if r['split']=='fit'])
    if len({r['sha256'] for r in items}) != len(items):
        raise ValueError('duplicated recording')
    block = np.array([r['block'] for r in items])
    if set(block[train]) & set(np.delete(block,train)):
        raise ValueError("training and test panels overlap")
    data, codes, peaks, centers, edges = encode(audio, train)
    burst = measure(audio, train)
    pair = views(data,burst,1.)
    nodes,leaves,out = hierarchy(pair,train,block)
    labels = names(items)
    def name_groups(groups):
        result = []
        for x in groups:
            s,n = np.unique(labels[x],return_counts=True)
            result.append(dict(zip(s,map(int,n))))
        return result
    groups = name_groups(leaves)
    development = {}
    for weight in (0., .5, 1.5, 2.):
        vv = [v[train] for v in views(data,burst,weight)]
        _,cluster,_ = hierarchy(vv,np.arange(len(train)),block[train])
        development[str(weight)] = name_groups([train[t] for t in cluster])
    def name(c):
        if c<0:
            return None
        d = groups[c]
        top = [k for k,v in d.items() if v==max(d.values())]
        return top[0] if len(top)==1 else None
    preds = dict(recursive=[name(j) for j in out])
    for k,z in {**data, "full":pair[0]}.items():
        preds[k] = accuracy(center(z,block),train,labels)
        preds['isolated_'+k] = accuracy(z,train,labels)
    scores = {}
    for part in ('string','pitch','both','G4_familiar','G4_new'):
        ix = [i for i,r in enumerate(items) if r['split']==part]
        scores[part] = {k: [sum(y[i]==labels[i] for i in ix), sum(y[i] is None for i in ix),len(ix)]
                        for k,y in preds.items()}
    # One common permuted codebook across both G4 patterns. Keep trials coupled.
    from itertools import permutations
    keys = sorted(set(labels))
    ix = [i for i,r in enumerate(items) if r['split'].startswith('G4')]
    perm = np.array(list(permutations(keys)))
    nulls = {}
    for k,y in preds.items():
        hits = (perm[:,[keys.index(labels[i]) for i in ix]] ==
                np.array([y[i] or '-' for i in ix])).sum(1)
        nulls[k] = dict(hits=int(hits[0]),null_hist=np.bincount(hits).tolist(),
                        fraction=float((hits>=hits[0]).mean()))
    return dict(nodes=nodes,groups=groups,assigned=out.tolist(), scores=scores, predictions=preds,
                dev_partitions=development, nulls=nulls, codebook=centers.round(8).tolist(),
                symbols=[c.tolist() for c in codes],peaks=[p.tolist() for p in peaks])


def panel(root):
    from hashlib import sha256
    from .bank import read
    items,audio = load(root)
    plus = [r['path'].replace('D4/', 'G4/') for r in items if r['path'].startswith('D4/')]
    np.random.default_rng(SEED+1).shuffle(plus)
    for p in plus:
        items.append(dict(path=p, split='G4_new' if p.split('_')[0].endswith('e') else 'G4_familiar',
                          sha256=sha256((root/p).read_bytes()).hexdigest(),marks=reference(root,p)))
        audio.append(read(root,p))
    for r in items:
        r['block'] = r['path'].split('/')[0]+r['path'].split('_')[0][-1]
    return items,audio


if __name__=='__main__':
    root = Path(sys.argv[1])
    items, audio = panel(root)
    result = run(items,audio)
    result['panel'] = items
    from .timing import evaluate
    result['timing'] = [evaluate(np.array(p), r['marks']) for p,r in zip(result['peaks'],items)]
    print(json.dumps(result,allow_nan=False))
