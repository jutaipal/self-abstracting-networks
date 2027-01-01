"""Estimate a transferable vowel change while retaining the supplied excitation."""
from pathlib import Path
import json

import numpy as np
from scipy.signal import stft, istft

from .data import HERE, RATE, VOWELS

FFT = dict(fs=RATE,nperseg=960,noverlap=840,nfft=2048)
FREQ = np.fft.rfftfreq(2048,1/RATE)
CENTERS = np.arange(225.,5401.,75.)
WIDTH = 110.+.036*CENTERS
FILTERS = np.exp(-.5*((FREQ-CENTERS[:,None])/WIDTH[:,None])**2)
FILTERS /= FILTERS.sum(1,keepdims=True)


def analyze(x):
    if x.ndim!=1 or len(x)<960 or not np.isfinite(x).all() or np.max(np.abs(x))==0:
        raise ValueError('need a finite, non-silent, mono 24 kHz syllable')
    _,t,z = stft(x,**FFT)
    energy = FILTERS@(np.abs(z)**2)
    db = 10*np.log10(energy + 1e-7*energy.max())
    contour = db-db.mean(0)
    return t*RATE/len(x), z, contour.T


def spectrum(x):
    u,_,contour = analyze(x)
    return np.median(contour[(u>=.48)&(u<=.83)], axis=0)


def rows(panel):
    return np.array([[spectrum(line[v]) for v in VOWELS] for line in panel.values()])


def fit(panels):
    # Equal weight per onset, then per bank. Remove each row's vocal colour.
    data = [rows(p) for p in panels.values()]
    return np.mean([(a-a.mean(1,keepdims=True)).mean(0) for a in data],axis=0)


def shift(profile, source, target):
    return np.clip(.7*(profile[VOWELS.index(target)]-profile[VOWELS.index(source)]),-16.,16.)


def render(x, profile, source, target):
    if source not in tuple(VOWELS) or target not in tuple(VOWELS):
        raise ValueError('one vowel symbol per argument')
    u,z,_ = analyze(x)
    if source==target:
        return x.copy()
    gain = np.interp(FREQ, np.r_[0,CENTERS,7000.], np.r_[0,shift(profile,source,target),0])
    cross = .5-.5*np.cos(np.pi*np.clip((u-.16)/.30,0,1))
    _,y = istft(z*10**(gain[:,None]*cross/20), **FFT)
    y = y[:len(x)]
    y *= np.linalg.norm(x)/max(np.linalg.norm(y),1e-12)
    w = .5-.5*np.cos(np.pi*np.clip((np.arange(len(x))/len(x)-.14)/.2,0,1))
    y = x+w*(y-x)
    return np.clip(y,-.99997,.99997)


def load_profile(path=HERE/'profile.json'):
    doc = json.loads(Path(path).read_text())
    p = np.array(doc['centered_db'])
    if (doc['version']!=1 or doc['vowels']!=VOWELS or doc['sample_rate']!=RATE
        or doc['centres_hz']!=CENTERS.tolist() or p.shape!=(len(VOWELS),len(CENTERS))
        or not np.isfinite(p).all()):
        raise ValueError('invalid profile')
    return p
