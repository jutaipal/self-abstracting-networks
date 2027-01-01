"""Voice adapter. Only anonymous observations enter the paired-view fitter."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.spatial.distance import cdist

from san.hasa.urhasa import UrHASA
from signed_recursive_autoseed.reversible_voice.human.cycles import SR, pcm, analysis, encode, Packet
from signed_recursive_autoseed.reversible_voice.human.edit import sources, steady, HERE, read
from signed_recursive_autoseed.reversible_voice.human.pilot import tone

SEED = 871326
OUT = Path(__file__).resolve().parent


def views(wave):
    spec = steady(wave)
    f = tone(wave)
    harmonic = np.interp(f*np.arange(1, 33), np.linspace(0, SR/2, len(spec)), spec)
    return spec[:300], harmonic - harmonic.mean()


def extend(bank, root):
    path = Path(root) / 'box/data/voices/martin/voyels/exports/mono'
    hashes = json.loads((HERE.parent/'results/metrics.json').read_text())['atlas']['files']
    extra = []
    for p in sorted(path.glob('_-u-*.wav')):
        if sha256(p.read_bytes()).hexdigest() != hashes['sung_'+p.name]:
            raise ValueError("unexpected extra recording")
        extra.append((p.name, pcm(read(p, SR))))
    if len(extra) != 4:
        raise ValueError("missing extra recordings")
    return dict(bank, french_u=extra)


def fit(bank, *, controls=False):
    rng = np.random.default_rng(SEED)
    examples = [(name, x, v) for v, takes in bank.items() for name, x in takes[:2]]
    rng.shuffle(examples)
    # Explicit name stripping before extraction and fitting.
    a, b = (np.stack(z) for z in zip(*(views(w/32768) for _, w, _ in examples)))
    model = UrHASA.primitives(a, b)
    z = np.array(model.groups)
    # Post-hoc naming only. Abstain on a mixed or duplicated class.
    truth = np.array([v for _, _, v in examples])
    names = {}
    for i in np.unique(z):
        members = set(truth[z == i])
        if len(members) == 1:
            v = members.pop()
            if np.all(z[truth == v] == i):
                names[int(i)] = str(v)
    held = []
    for v, takes in bank.items():
        for name, x in takes[2:]:
            l, r = views(x/32768)
            c = model.assign(l, r)
            held.append(dict(name=name, actual=v, predicted=names.get(c),
                             left=names.get(int(cdist(l[None], model.left).argmin())),
                             right=names.get(int(cdist(r[None], model.right).argmin()))))
    result = dict(seed=SEED, order=[n for n, _, _ in examples], groups=model.groups,
                  names=names, curve=model.curve, held=held,
                  hits=sum(t['actual'] == t['predicted'] for t in held))
    if controls:
        def sizes(x, y):
            return len(UrHASA.primitives(x, y).left)
        permutation = rng.permutation(len(z))
        again = UrHASA.primitives(a[permutation], b[permutation])
        g = np.array(again.groups)[np.argsort(permutation)]
        if not np.array_equal(g[:, None] == g, z[:, None] == z):
            raise AssertionError("order-sensitive partition")
        result['unpaired_counts'] = [sizes(a, b[rng.permutation(len(z))]) for _ in range(99)]
        result['noise_counts'] = [sizes(rng.normal(size=a.shape), rng.normal(size=b.shape))
                                  for _ in range(99)]
        result['shuffled_purity'] = [
            sum(len(set(p[z == k])) == 1 for k in np.unique(z))
            for p in (rng.permutation(truth) for _ in range(999))]
    # Synthesis profiles are moments of the learned groups. No target phase is stored.
    spectra = np.stack([steady(w/32768) for _, w, _ in examples])
    dictionary = np.stack([spectra[z == k].mean(0) for k in np.unique(z)])
    result['primitives'] = dict(envelope=np.round(dictionary[:, :300], 6).tolist(),
                                harmonics=np.round(model.right, 6).tolist())
    return model, names, dictionary, result


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1])
    bank = sources(root)
    results = {k: fit(panel, controls=True)[-1]
               for k, panel in [('original', bank), ('extended', extend(bank, root))]}
    print(json.dumps(results, sort_keys=True, indent=2, allow_nan=False))
