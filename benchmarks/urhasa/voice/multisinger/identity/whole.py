"""Full sung trajectories. One audio recording in, one recording out."""
from hashlib import sha1, sha256
from pathlib import Path
from io import BytesIO
import json

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, find_peaks
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
SEED = 290451
RATE = 16000
BANKS = ('ALYS','Doro','Kumi')


def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def load(root):
    rows = json.loads((HERE/'recordings.json').read_text())
    out, seen = [], set()
    for r in rows:
        raw = (root/r['local']).read_bytes()
        if sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=r['sha']:
            raise ValueError('changed file '+r['local'])
        rate,y = wavfile.read(BytesIO(raw))
        if rate!=44100 or y.ndim!=1 or y.dtype!=np.int16 or len(y)<3*rate:
            raise ValueError('unexpected recording')
        digest = sha256(y.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError('duplicate waveform')
        seen.add(digest)
        z = resample_poly(y.astype(float),RATE,rate)
        out.append(np.rint(z*(27000/np.max(abs(z)))).astype('<i2'))
    ix = np.random.default_rng(SEED).permutation(len(rows))
    return [rows[i] for i in ix],[out[i] for i in ix]


def spectrum(pcm):
    x = pcm.astype(float)/32768.
    hz = np.fft.rfftfreq(512,1/RATE)
    win = np.lib.stride_tricks.sliding_window_view(np.pad(x,240),480)[::160]
    p = abs(np.fft.rfft(win*np.hanning(480),512,axis=1))**2
    edges = np.geomspace(140,8000,21)
    bands = np.stack([p[:,(hz>=a)&(hz<b)].sum(1) for a,b in zip(edges,edges[1:])],axis=1)
    power = bands.sum(1)
    scale = np.quantile(power,.90)
    if scale<=0:
        raise ValueError("insufficient vocal energy")
    ac = np.fft.irfft(p,axis=1)
    periodic = ac[:,35:150].max(1)/(ac[:,0]+scale*1e-9)
    noise = np.sum(p[:,hz>4200],axis=1)/(power+scale*1.e-8)
    level = 10*np.log10(power/scale+1e-8)
    freq = 10*np.log10(bands/scale+1e-7)
    good = np.flatnonzero((level>-19)&(periodic>.36))
    if len(good)<30:
        raise ValueError('no voiced span')
    lo,hi = max(0,good[0]-14), min(len(p),good[-1]+12)
    return freq[lo:hi],level[lo:hi],periodic[lo:hi],noise[lo:hi],int(lo)


def complete(peaks,delta,pen):
    # Select complete [-18,+15] windows *before* the +7 look-ahead.
    p = peaks[(peaks>=18)&(peaks+15<len(pen))]
    return p[(delta[p]>2)&(pen[p+7]>-14)]


def features(pcm):
    f,db,vo,noise,lo = spectrum(pcm)
    # Recurrent rises in low-frequency voicing. No count, file marks or supplied
    # boundaries. Context either side remains on the original timeline.
    energy = 10*np.log10((10**(.1*f[:,:13])).sum(1)+1e-8)
    pen = gaussian_filter1d(energy.clip(-50,4)+vo*16,1.15)
    delta = np.roll(pen,-3)-np.roll(pen,3)
    delta[:3]=delta[-3:]=0
    peaks = find_peaks(delta, distance=29, prominence=2)[0]
    peaks = complete(peaks,delta,pen)
    if not len(peaks):
        raise ValueError('missing interior changes')
    shape = f-f.mean(1,keepdims=True)
    shape -= np.median(shape[db>-9],axis=0)
    q = np.c_[shape/13, db.clip(-55,5)/6, vo*5, np.sqrt(noise)*4]
    # Characterise both sides of each transition relative to the surrounding sound.
    anchors = q[peaks[:,None]+np.arange(-18,16)]
    base = .5*(anchors[:,:4].mean(1)+anchors[:,-5:].mean(1))
    z = anchors-base[:,None]
    cells = np.stack([z[:,a:b].mean(1) for a,b in
                      [(0,5),(5,10),(10,14),(14,17),(17,19),(19,22),(22,27),(27,34)]],1)
    line = np.r_[q.mean(0),q.std(0)]
    trajectory = np.median(cells,axis=0).ravel()
    change = np.median(np.diff(cells,axis=1),axis=0).ravel()
    burst = np.median(np.concatenate([z.min(1),z.max(1)],1),axis=0)
    return (line,trajectory,change,burst),(peaks+lo)
