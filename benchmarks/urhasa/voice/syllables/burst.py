"""Resolve short releases hidden by pooling over sustained frames."""
import numpy as np
from scipy.signal import resample_poly
from scipy.spatial.distance import pdist
from .timing import features
from .consensus import detect


def release(x, peaks):
    y = resample_poly(x,80,147)
    w = np.lib.stride_tricks.sliding_window_view(np.pad(y,180),360)[::60]
    power = abs(np.fft.rfft(w*np.hanning(360),512))**2
    power /= np.quantile(power.sum(1), .90)+1e-12
    spec = np.stack([power[:,a:b].sum(1) for a,b in
                     zip([3,11,21,32,43,64,86,107,149,192],[11,21,32,43,64,86,107,149,192,240])],1)
    high = 10*np.log10(spec[:,4:].sum(1)+1e-10)
    full = 10*np.log10(spec.sum(1)+1e-10)
    onset = high - np.roll(high,6) + .22*high
    rng = np.clip(4*peaks[1:,None]+np.arange(-41,8),7,len(onset)-12)
    t = rng[np.arange(len(rng)),onset[rng].argmax(1)]
    burst = 10*np.log10(spec+1e-9)
    cells = [burst[t[:,None]+np.arange(i,j)].mean(1)
             for i,j in ((0,3),(3,7),(7,11))]
    # Keep spectral shape of the transient relative to level.
    return np.median(np.column_stack([c-c.mean(1,keepdims=True) for c in cells]),axis=0)


def measure(audio, train):
    z = np.stack([release(x,detect(features(x))[0]) for x in audio])
    return z / np.median(pdist(z[train]))
