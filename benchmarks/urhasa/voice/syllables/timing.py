"""Find return to voicing from the waveform alone, under a repeated-pulse prior."""
import numpy as np
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from .bank import SR

HOP = .010


def features(x):
    y = resample_poly(x, 80, 147)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, 360), 720)[::240]
    z = windows*np.hanning(720)
    p = abs(np.fft.rfft(z, 1024))**2
    hz = np.fft.rfftfreq(1024, 1/24000)
    edges = np.geomspace(115, 11500, 29)
    power = np.stack([p[:,(hz>=a)&(hz<b)].sum(1) for a,b in zip(edges,edges[1:])],1)
    power /= np.quantile(power.sum(1), .9) + 1e-14
    spec = 10*np.log10(power+1e-7)
    db = 10*np.log10(power.sum(1)+1e-8)
    ac = np.fft.irfft(p, 1024)
    voice = ac[:,62:180].max(1)/(ac[:,0]+1e-12)
    high = 10*np.log10((power[:,21:].sum(1)+1e-9)/(power.sum(1)+1e-9))
    return spec, db, voice, high


def locate(feat):
    spec,db,voice,high = feat
    # Onsets of vowels exhibit a return of low-band energy and periodicity.
    env = np.clip(10*np.log10((10**(spec[:,:17]/10)).sum(1)), -45, 4)
    smooth = gaussian_filter1d(env + 13*voice, 1)
    change = np.roll(smooth,-3)-np.roll(smooth,3)
    change[:3] = change[-3:] = 0
    impact = np.sqrt(np.maximum(change, 0)) * np.clip((np.roll(env,-5)+32)/20, 0, 1)
    impact[-6:] = 0
    best = -np.inf
    # The period and phase are inferred separately on every recording.
    for period in range(33, 64):
        pos = np.arange(len(impact))
        phases = np.bincount(pos%period, weights=impact, minlength=period)
        votes = gaussian_filter1d(phases, 2.5, mode='wrap')
        score = (votes.max()-votes.mean())*np.sqrt(period)
        if score > best:
            best, gap, phase = score, period, int(votes.argmax())
    peaks = []
    for center in range(phase-gap, len(impact)+gap, gap):
        lo,hi = max(0,center-10), min(len(impact),center+11)
        if lo>=hi:
            continue
        j = lo + int(np.argmax(impact[lo:hi]-.025*(np.arange(lo,hi)-center)**2))
        if impact[j] > .22*impact.max() and j+10 < len(impact):
            peaks.append(j)
    return np.array(peaks, dtype=int), gap


def evaluate(peaks, marks):
    d = np.abs(peaks[:,None]*10 - np.array(marks)[None,:])
    i,j = linear_sum_assignment(np.minimum(d, 100))
    return dict(matched=int((d[i,j]<=60).sum()), estimates=(10*peaks).tolist(),
                n=len(marks), errors=np.round(d[i,j],2).tolist())


if __name__ == '__main__':
    import sys, json
    from pathlib import Path
    from .bank import load
    items, audio = load(Path(sys.argv[1]))
    out = []
    for item, x in zip(items,audio):
        f = features(x)
        peaks, gap = locate(f)
        out.append(dict(period=gap, **evaluate(peaks,item['marks'])))
    print(json.dumps(out, indent=2))
