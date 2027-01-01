"""Experimental VCV singing synthesis with Milk by Xepheris. Phonetic exercises only."""
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .bank import HERE, SR, read, SEED
from .timing import features
from .discover import V, untrimmed
from scipy.cluster.vq import vq

REQUESTS = [
    ('A3','k m sh r s n p'), ('F3','m p r k n t sh'),
    ('A3','s t n p m sh k'), ('F3','sh r m s k p n'),
    ('A3','r n t m k s p'), ('F3','p k s sh t r m')]
R = SR//20


def unit(x):
    return x / max(1e-8, np.linalg.norm(x))


def fade(x):
    t = np.minimum(np.arange(len(x)),np.arange(len(x))[::-1])
    return x*np.sin(np.minimum(t/(.035*SR),1)*np.pi/2)**2


@dataclass
class Gesture:
    row: int
    j: int
    pitch: str
    learned: str
    named: str
    previous: str
    current: str
    left: int
    right: int
    x: np.ndarray
    begin: int
    end: int
    lead: np.ndarray
    tail: np.ndarray
    before: tuple
    after: tuple


def context(path, a, b, first):
    before = () if first else path[a:a+3]
    after = path[b-3:b]
    if (not first and (a<0 or len(before)!=3)) or b<3 or len(after)!=3:
        raise ValueError("incomplete join context")
    return before, after


def build(root):
    study = json.loads((HERE/'hierarchy.json').read_text())
    nuclei = json.loads((HERE/'nuclei.json').read_text())
    book = np.array(study['codebook'])
    library = []
    streams = {}
    for number, contexts in nuclei['contexts'].items():
        i = int(number)
        item = study['panel'][i]
        name = item['path']
        if item['split']!='fit' or sha256((root/name).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError("source outside fitting set or wrong bank")
        y = read(root, name)
        # Use the same frozen codebook at the join, including frames past
        # the line-descriptor crop. Verify that the interior has not changed.
        path = tuple(map(int,vq(untrimmed(features(y)), book)[0]))
        y /= np.sqrt(np.mean(y*y))
        p = np.array(study['peaks'][i])
        period = int(np.median(np.diff(p)))
        mid = (p + round(.36*period))*441
        if mid[-1]+R >= len(y):
            raise ValueError("no final voiced region")
        truth = Path(name).stem.split('_')
        consonant = truth[0][:-1]
        learned = study['predictions']['recursive'][i]
        streams[i] = tuple(study['symbols'][i])
        if path[max(0,p[0]-10):p[-1]+16] != streams[i]:
            raise ValueError('different acoustic symbols')
        def contour(pos):
            s = y[pos-R:pos+R]
            mag = abs(np.fft.rfft(s*np.hanning(len(s)),8192))
            z = np.log(gaussian_filter1d(mag, 19)[25:1050:9]+1.e-5)
            return unit(z-z.mean())
        for j in range(len(p)):
            a = mid[j-1] if j else 0
            b = mid[j]
            before, after = context(path,a//441,b//441,j==0)
            library.append(Gesture(i, j, name[:2], learned, consonant,
                                   truth[j-1][-1] if j else '-',truth[j][-1],
                                   contexts[j-1] if j else -1, contexts[j], y, a,b,
                                   contour(a) if j else None,contour(b),
                                   before,after))
    return library,streams


def prices(paths):
    table = {}
    for k in (2,3,4):
        c = Counter(tuple(z) for p in paths.values() for z in zip(*(p[t:] for t in range(k))))
        den = Counter()
        for key,count in c.items():
            den[key[:-1]] += count
        table[k] = c,den
    def price(a,b):
        tokens = a.after + b.before
        pivot = len(a.after)
        terms = []
        for k,(c,d) in table.items():
            for i in range(max(0,pivot-k+1),min(pivot,len(tokens)-k+1)):
                z=tokens[i:i+k]
                terms.append(-np.log2((c[z]+.5)/(d[z[:-1]]+.5*V)))
        if len(terms)!=6 or not np.isfinite(terms).all():
            raise ValueError("invalid k-mer score")
        return float(np.mean(terms))
    return price


def solve(bank, pitch, request, price, mode, rng):
    layers = []
    for j,c in enumerate(request):
        layer = [g for g in bank if g.pitch==pitch and (g.j==0)==(j==0)
                 and (g.named if mode=='fixed' else g.learned)==c]
        if not layer:
            raise ValueError("unavailable request")
        layers.append(layer)
    if mode=='random':
        return [layer[rng.integers(len(layer))] for layer in layers]
    costs = np.zeros(len(layers[0]))
    parents = []
    for a,b in zip(layers,layers[1:]):
        def join(u,v):
            score = np.linalg.norm(u.tail-v.lead)
            if mode!='global':
                score += .08*price(u,v)
            if mode=='fixed':
                score += 3*(u.current!=v.previous)
            elif mode=='learned':
                score += 3*(u.right!=v.left)
            return score
        total = np.array([[join(u,v) for v in b] for u in a])+costs[:,None]
        parents.append(total.argmin(0))
        costs = total.min(0)
    route = [int(costs.argmin())]
    for parent in parents[::-1]:
        route.append(int(parent[route[-1]]))
    return [layer[i] for layer,i in zip(layers,route[::-1])]


def combine(path):
    # Overlap the sustained vowel, leaving the real consonant and its two
    # transitions intact. Phase search is bounded to +/- 12 ms.
    width = 2*R
    w = .5-.5*np.cos(np.linspace(0,np.pi,width))
    y = path[0].x[:path[0].end+R]
    alignment = []
    for j,g in enumerate(path[1:],1):
        m = int(.012*SR)
        x = g.x
        stop = min(len(x),g.end+R+(int(.095*SR) if j==len(path)-1 else 0))
        segment = x[g.begin-R-m:g.begin+R+m]
        a = y[-width:]
        power = np.r_[0,np.cumsum(segment*segment)]
        corr = signal.correlate(segment,a,mode='valid',method='fft')
        corr /= np.maximum(1e-10, np.linalg.norm(a)*np.sqrt(power[width:]-power[:-width]))
        off = int(corr.argmax())
        b = x[g.begin-R-m+off:stop]
        # Match local energy near the splice, then relax back to line level.
        gain = np.clip(np.linalg.norm(a)/max(np.linalg.norm(b[:width]),1e-7),.65,1.55)
        b = b*(1+(gain-1)*np.exp(-np.arange(len(b))/(.14*SR)))
        y = np.r_[y[:-width],(1-w)*a+w*b[:width], b[width:]]
        alignment.append(float(corr[off]))
    y = signal.resample_poly(fade(y),80,147)
    return y*.83/max(abs(y)), alignment


def render(root, folder):
    folder.mkdir(exist_ok=True,parents=True)
    bank, streams = build(root)
    price = prices(streams)
    rng = np.random.default_rng(SEED)
    results = []
    for i,(pitch,seq) in enumerate(REQUESTS):
        record = dict(pitch=pitch, request=seq.split())
        for mode in ('learned','fixed','global','ordered','random','control'):
            if mode=='control':
                # Full synthesis of a single line, as a positive listening control.
                options = sorted({g.row for g in bank if g.pitch==pitch and g.learned==seq.split()[0]})
                path = [g for g in bank if g.row==options[i%len(options)]]
            else:
                path = solve(bank,pitch,seq.split(),price,mode,rng)
            y,align = combine(path)
            np.save(folder/f'{i}-{mode}.npy',y)
            record[mode] = dict(choices=[[g.row,g.j] for g in path],
                 consonants=[g.named for g in path],vowels=[g.current for g in path],
                 alignment=np.round(align,5).tolist(),
                 compatible=[g.current==h.previous for g,h in zip(path,path[1:])],
                 bits=[price(g,h) for g,h in zip(path,path[1:])])
        results.append(record)
    return results


if __name__=='__main__':
    print(json.dumps(render(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
