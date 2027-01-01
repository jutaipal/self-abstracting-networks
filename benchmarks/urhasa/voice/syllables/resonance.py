"""Second timing view. Nasal closures retain periodic energy, losing upper resonances."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .timing import features, evaluate


def rebounds(feat):
    spec, db, voice, high = feat
    energy = np.clip(10*np.log10((10**(spec[:,10:20]/10)).sum(1)), -60, 0)
    smooth = gaussian_filter1d(energy + 18*voice, 1.4)
    rise = np.roll(smooth, -4)-np.roll(smooth,4)
    impact = np.sqrt(np.maximum(rise, 0)) * np.clip((np.roll(smooth, -6)+35)/25, 0, 1)
    impact[:4] = impact[-6:] = 0
    best = -np.inf
    for period in range(33, 64):
        phases = np.bincount(np.arange(len(impact))%period, weights=impact, minlength=period)
        votes = gaussian_filter1d(phases, 3., mode='wrap')
        score = (votes.max()-votes.mean())*np.sqrt(period)
        if score > best:
            best, gap, phase = score, period, int(votes.argmax())
    peaks = []
    for center in range(phase-gap, len(impact)+gap, gap):
        lo, hi = max(0,center-10), min(len(impact),center+11)
        if lo>=hi:
            continue
        j = lo + int(np.argmax(impact[lo:hi]-.015*(np.arange(lo,hi)-center)**2))
        if impact[j] > .15*impact.max() and j+16 < len(impact):
            peaks.append(j+2)
    return np.array(peaks, dtype=int), gap


if __name__ == '__main__':
    import sys, json
    from pathlib import Path
    from .bank import load
    items, audio = load(Path(sys.argv[1]))
    output = []
    for item, x in zip(items,audio):
        peaks, gap = rebounds(features(x))
        output.append(dict(period=gap, **evaluate(peaks,item['marks'])))
    print(json.dumps(output, indent=2))
