"""Fit acoustic corrections from calibration tokens. Never opens external test recordings."""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.signal import resample_poly, correlate, find_peaks
from scipy.ndimage import gaussian_filter1d
from .vela import Vela, VOWELS, CONSONANTS, LEXICON, HERE, ORIGINAL
from .data import read
from .model import frames, basis, BANDS
from ..hasa_singer import HASASingingEngine

SEED = 78121
CORE = (BANDS>=140)&(BANDS<=5400)
DB = 20/np.log(10)


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def centre(x):
    # The same 200 ms window for every sustained vowel, at its temporal midpoint.
    if len(x)<3200:
        raise ValueError('need >= 200 ms')
    mid = len(x)//2
    return x[mid-1600:mid+1600]


def envelope(x):
    s = frames(centre(x),False).mean(0)
    return s-s[CORE].mean()


def pitch(x,*,legacy=False):
    z = centre(x)
    z = z-z.mean()
    a = correlate(z,z,mode='full',method='fft')[len(z)-1:]
    if a[0]<1e-12:
        raise ValueError('silent pitch window')
    if legacy:
        a = a/a[0]
    else:
        # Normalize the overlapping segments at each lag. A common zero-lag
        # denominator biases finite-window pitch estimates toward short lags.
        sq = np.r_[0.,np.cumsum(z*z)]
        lags = np.arange(212)
        den = np.sqrt(sq[len(z)-lags]*(sq[-1]-sq[lags]))
        a = a[:len(lags)]/np.maximum(den,1e-12)
    peaks = find_peaks(a)[0]
    peaks = peaks[(peaks>=40)&(peaks<=210)]
    if not len(peaks):
        raise ValueError('no periodic peak between 76 and 400 Hz')
    p = (peaks[np.argmax(a[peaks])] if legacy else
         peaks[a[peaks]>=.98*a[peaks].max()][0])
    if a[p]<.4:
        raise ValueError('unreliable pitch')
    shift = .5*(a[p-1]-a[p+1])/(a[p-1]-2*a[p]+a[p+1])
    return float(16000/(p+shift))


def engine(controller):
    return HASASingingEngine(learned_voice=controller,numpy_inference=True)


def utter(synth,vowel,hz,onset='',seed=SEED):
    # Explicit vowel binding avoids the upstream parser's unknown-word fallback.
    midi = 69+12*np.log2(hz/440)
    y = synth.synthesize_note(midi,.46,lyric=onset+'a' if onset else '',
                              vowel=LEXICON[vowel],choir_width=0,vibrato_cents=0,seed=seed)[0]
    return resample_poly(y,160,441)


def acoustic_reference(root,legacy=False):
    old = json.loads((HERE/'results/metrics.json').read_text())['atlas']['files']
    by_v = {k:[] for k in VOWELS}
    for name,digest in sorted(old.items()):
        path = root/'box/data/voices/martin/voyels/exports/mono'/name.removeprefix('sung_')
        key = path.name.split('-')[1]
        if key=='u':  # French u is not the vowel in "oo".
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'wrong recording: {path}')
        x = read(path)
        by_v['u' if key=='ou' else key].append(dict(name=name,hz=pitch(x,legacy=legacy),s=envelope(x).tolist()))
    if any(len(r)!=4 for r in by_v.values()):
        raise ValueError('incomplete source')
    return by_v


def vowel_gap(bank,ref,indices):
    synth = engine(bank)
    sums = []
    for v in VOWELS:
        residual = []
        for j in indices:
            t = ref[v][j]
            residual.append(t['s']-envelope(utter(synth,v,t['hz'])))
        sums.append(np.mean(residual,0))
    return np.stack(sums)


def motion_target():
    with np.load(HERE/'results/onset_train.npz',allow_pickle=False) as z:
        x,v,y = z['x'],z['dev'],z['y']
    if not np.all(y.reshape(-1,4)==np.array(CONSONANTS)):
        raise ValueError('unexpected grouping')
    return [contrasts(a.reshape(-1,4,12,48).mean(0)) for a in (x,v)]


def contrasts(x):
    return x-x.mean(0)


def motion_synth(bank,hz):
    synth = engine(bank)
    return contrasts(np.mean([[frames(utter(synth,v,hz,c),True)
                               for c in CONSONANTS] for v in VOWELS],0))


def loss(gap):
    return float(DB*np.mean(np.sqrt((gap[...,CORE]**2).mean(-1))))


def approximation(gap,rank):
    # An unconditional residual and nested modes. No vowel-specific constants.
    u = gap.reshape(len(gap),-1)
    mean = u.mean(0)
    vt = basis(u-mean,rank)
    return (mean+(u-mean)@vt.T@vt).reshape(gap.shape)


def fit_source(ref):
    # Follow-up after the development residual showed a persistent 2–3 kHz excess.
    # One coordinate at a time, default retained unless dev improves by 0.1 dB.
    source = ORIGINAL
    trace = []
    for j,values in enumerate(((1.,.5,.25,.125,.0625), (1.,.75,.5,.25), (28,64))):
        errors = []
        for value in values:
            trial = source[:j]+(value,)+source[j+1:]
            gap = vowel_gap(Vela(source=trial),ref,[3])
            errors.append(loss(gap))
        i = int(np.argmin(errors))
        if errors[i]<errors[0]-.1:
            source = source[:j]+(values[i],)+source[j+1:]
        trace.append(dict(values=values,errors=errors,selected=source[j]))
    return source,trace


def fit_vowel(ref,shared=False,source=ORIGINAL):
    bank,log = Vela(source=source),[]
    valid = loss(vowel_gap(bank,ref,[3]))
    for iteration in range(3):
        start = valid
        tr = vowel_gap(bank,ref,[0,1,2])
        candidates = []
        for rank in ([0] if shared else range(5)):
            d = gaussian_filter1d(approximation(tr,rank),.75,axis=-1)
            d = np.clip(.70*d,-1.2,1.2)
            updated = Vela(bank.rounds+(d,),base=bank.base,source=bank.source)
            raw = loss(vowel_gap(updated,ref,[3]))
            candidates.append((raw+.12*rank,rank,raw,updated))
        penalized,r,raw,win = min(candidates,key=lambda t:t[:2])
        accept = penalized<start-.03
        log.append(dict(step=iteration+1,train=loss(tr),dev_before=start,
                        dev_candidates=[z[2] for z in candidates],rank=r,accept=accept))
        if not accept:
            break
        bank,valid = win,raw
    return bank,log


def fit_motion(bank):
    tr,dev = motion_target()
    log = []
    base = loss(dev-motion_synth(bank,186.0))
    for iteration in range(3):
        gap = tr-motion_synth(bank,132.0)
        candidates = []
        for rank in (1,2,3):
            d = gaussian_filter1d(approximation(gap,rank),.75,axis=-1)
            d = np.clip(.65*d,-.85,.85)
            updated = Vela(bank.rounds,bank.motion+(d,),bank.base,bank.source)
            raw = loss(dev-motion_synth(updated,186.0))
            candidates.append((raw+.04*rank,rank,raw,updated))
        penalized,r,raw,win = min(candidates,key=lambda t:t[:2])
        accept = penalized<base-.03
        log.append(dict(step=iteration+1,train=loss(gap),dev_before=base,
                        dev_candidates=[z[2] for z in candidates],rank=r,accept=accept))
        if not accept:
            break
        bank,base = win,raw
    return bank,log


def fit(ref,out):
    out.mkdir(exist_ok=True,parents=True)
    write(out/'targets.json',ref)
    source,trace = fit_source(ref)
    write(out/'source.json',trace)
    print('Source settings',source,flush=True)
    shared,first = fit_vowel(ref,True,source)
    shared.save(out/'shared.json')
    bank,second = fit_vowel(ref,source=source)
    bank,third = fit_motion(bank)
    bank.save(out/'vela.json')
    result = dict(seed=SEED,shared=first,vowels=second,onsets=third,
                  dev_vowel_db={k:loss(vowel_gap(m,ref,[3])) for k,m in
                                [('prior',Vela()),('shared',shared),('vela',bank)]},
                  dev_onset_db=loss(motion_target()[1]-motion_synth(bank,186.0)))
    write(out/'development.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,help='recompute calibration grids from Vocobox checkout')
    ap.add_argument('--legacy-pitch',action='store_true',help='replay original frozen pitch estimates')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    ref = (acoustic_reference(args.data,args.legacy_pitch) if args.data else
           json.loads((HERE/'vela_results/targets.json').read_text()))
    fit(ref,args.out)
