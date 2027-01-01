"""Unsupervised acoustic symbols, marginal and ordered sequence descriptors."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.spatial.distance import cdist, pdist
from scipy.cluster.hierarchy import linkage, cut_tree

from san.hasa.urhasa import UrHASA
from .bank import load, SEED
from .timing import features
from .consensus import detect

V = 12


def grams(paths, k, size=V):
    # Overlap within a recording. Never concatenate across recording boundaries.
    radix = size**np.arange(k-1, -1, -1)
    out = []
    for path in paths:
        ids = np.lib.stride_tricks.sliding_window_view(path, k) @ radix
        out.append(np.bincount(ids, minlength=size**k)/len(ids))
    return np.stack(out)


def untrimmed(f):
    s, db, periodic, high = f
    s = s.reshape(len(s), 14, 2).mean(2)
    shape = (s - s.mean(1, keepdims=True))/15
    z = np.column_stack((shape, (db.clip(-54, 6)/12), periodic*4, high.clip(-48,0)/12))
    return z


def frames(x):
    f = features(x)
    peaks, gap, chosen = detect(f)
    z = untrimmed(f)
    # Trim exterior pauses. Repeated transitions, excluding the initial attack.
    p = peaks[1:]
    if not len(p):
        raise ValueError("no detected internal transition")
    spans = np.clip(p[:,None]+np.arange(-16,10)[None,:],0,len(z)-1)
    edges = z[spans]
    # Keep closure, release and early vowel detail. Scale the full line for level.
    sections = [edges[:,i:j].mean(1) for i,j in [(0,6),(6,12),(12,16),(16,19),(19,26)]]
    landmarks = np.column_stack(sections)
    line = z[max(0,peaks[0]-10):peaks[-1]+16]
    return line, landmarks, peaks


def encode(audio, train):
    parts = [frames(x) for x in audio]
    lines, edges, peaks = zip(*parts)
    # Restrict the codebook and distance scales to the training set.
    feed = np.concatenate([lines[i] for i in train])
    centers = kmeans2(feed, V, iter=35, minit='++', missing='raise', seed=SEED)[0]
    tokens = [vq(x, centers)[0] for x in lines]
    rng = np.random.default_rng(SEED)
    shuf = [rng.permutation(t) for t in tokens]
    if not np.array_equal(grams(tokens,1), grams(shuf,1)):
        raise AssertionError('marginals changed')
    def scale(x):
        return x / max(1e-10, np.median(pdist(x[train])))
    pooled = scale(np.stack([np.r_[y.mean(0), y.std(0)] for y in lines]))
    trace = scale(np.stack([np.median(t,axis=0) for t in edges]))
    def series(paths):
        blocks = [scale(np.sqrt(grams(paths,k))) for k in range(1,5)]
        global_view = np.column_stack([pooled, blocks[0]])
        return global_view, np.column_stack([*blocks[1:]])/np.sqrt(3)
    global_view, local = series(tokens)
    _, broken = series(shuf)
    return dict(global_only=global_view, kmers=local, both=np.c_[global_view,local],
                shuffled=np.c_[global_view,broken], trajectory=trace,
                combined=np.c_[global_view,local,trace]), tokens, peaks, centers, edges


def names(items):
    return np.array([r['path'].split('/')[1].split('_')[0][:-1] for r in items])


def accuracy(x, train, labels):
    # Downstream naming baseline. The closest training line supplies the label.
    order = cdist(x, x[train]).argmin(1)
    return labels[train][order].tolist()


def study(items, audio):
    train = np.array([i for i,r in enumerate(items) if r['split']=='fit'])
    data, codes, peaks, centers, edges = encode(audio, train)
    x = data['combined']
    # Compare complete and order-aware views. Both require repeated evidence.
    views = (x, np.column_stack((data['both'], 1.5*data['trajectory'])))
    model = UrHASA.primitives(*(v[train] for v in views), minimum=4, floor=.12)
    ids = np.array(model.groups)
    inferred = [model.assign(a,b) for a,b in zip(*views)]
    # Names first enter here, after the dictionary is frozen.
    labels = names(items)
    groups = {}
    for c in np.unique(ids):
        keys, cnt = np.unique(labels[train][ids==c],return_counts=True)
        groups[int(c)] = dict(zip(keys, map(int,cnt)))
    def translate(c):
        if c is None:
            return None
        m = groups[c]
        best = [k for k,v in m.items() if v==max(m.values())]
        return best[0] if len(best)==1 else None
    predictions = {k:accuracy(z,train,labels) for k,z in data.items()}
    predictions['consensus'] = [translate(c) for c in inferred]
    scores = {}
    for part in ('string','pitch','both'):
        ix = [i for i,r in enumerate(items) if r['split']==part]
        scores[part] = {k: [sum(y[i]==labels[i] for i in ix), sum(y[i] is None for i in ix),len(ix)]
                        for k,y in predictions.items()}
    return dict(curve=model.curve, groups=groups, train=train.tolist(), memberships=model.groups,
                assigned=inferred, scores=scores, predictions=predictions,
                symbols=[c.tolist() for c in codes], vocabulary=centers.round(7).tolist())


if __name__ == '__main__':
    items, audio = load(Path(sys.argv[1]))
    print(json.dumps(study(items,audio), allow_nan=False))
