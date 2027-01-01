"""Isolated-vowel and CV editing on the rolled-back packets. CPU only."""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft, istft, resample_poly
from ..data import read
from .cycles import SR, pcm, analysis, encode, Packet

HERE = Path(__file__).resolve().parent
VOWELS = tuple('aeiou')
RANK = 8
WORDS = dict(l='law',r='raw',m='ma',w='wah',s='saw',sh='shaw',f='far',p='pa',t='ta',k='car')
# Approximate speech boundaries in seconds in the specified Flite rms render.
CUT = dict(l=(.137,.305),r=(.142,.323),m=(.131,.258),w=(.136,.260),
           s=(.118,.301),sh=(.136,.355),f=(.118,.222),p=(.155,.234),
           t=(.117,.232),k=(.119,.221))
NFFT = 2048
STRIDE = 196
FFT = dict(fs=SR,nperseg=1568,noverlap=1568-STRIDE,nfft=NFFT)


def sources(root):
    hashes = json.loads((HERE.parent/'results/metrics.json').read_text())['atlas']['files']
    bank = {v:[] for v in VOWELS}
    for name,digest in sorted(hashes.items()):
        path=Path(root)/'box/data/voices/martin/voyels/exports/mono'/name.removeprefix('sung_')
        vowel=path.name.split('-')[1]
        if vowel=='u':
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'wrong source: {name}')
        bank['u' if vowel=='ou' else vowel].append((path.name,pcm(read(path,SR))))
    if not all(len(row)==4 for row in bank.values()):
        raise ValueError('wrong token count')
    return bank


def segment(x):
    # Filterbank magnitudes, with bandwidth above the individual pitch lines.
    f,t,z=stft(x,**FFT)
    a=gaussian_filter1d(abs(z),85*NFFT/SR,axis=0)
    return f,t,z,np.log(np.maximum(a,1e-7))


def steady(y):
    f,t,_,s = segment(y)
    spectrum = np.median(s[:,(t>.22*t[-1])&(t<.78*t[-1])],axis=1)
    return spectrum-spectrum[(f>140)&(f<4500)].mean()


def profiles(bank):
    # Learn contrasts in the compressed domain from other utterances only.
    out={}
    for v in VOWELS:
        takes=[Packet.load(encode(analysis(x),RANK)).render() for _,x in bank[v][:3]]
        out[v]=np.median([steady(y) for y in takes],axis=0)
    return out


def taper(y):
    t=np.minimum(np.arange(len(y)),np.arange(len(y))[::-1])
    return y*np.sin(.5*np.pi*np.minimum(t/(.009*SR),1))**2


def rms(x):
    return float(np.sqrt(np.mean(x*x)+1e-16))


def invert(z,n):
    return istft(z,**FFT)[1][:n]


def recolour(y,source,target,palette):
    if source==target:
        return y.copy()
    f,t,z,s=segment(y)
    # Iterative analysis of the rendered envelope. Preserve individual phase,
    # microtiming and dynamics. No target waveform participates in the edit.
    goal = palette[target]
    movement = goal-palette[source]
    band = np.clip((8500-f)/2500,0,1)
    gain = np.clip(movement,-3.0,3.0)*band
    for i in range(3):
        out = invert(z*np.exp(gain[:,None]),len(y))
        if i<2:
            correction = goal-steady(out)
            gain = np.clip(gain+.72*correction*band,-3.8,3.8)
    return out*(rms(y)/rms(out))


def speech_examples(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    bank={}
    for c,w in WORDS.items():
        p=folder/(w+'.wav')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','lavfi',
                         '-i','flite=text='+w+':voice=rms','-ar','16000','-ac','1',str(p)],check=True)
        bank[c]=read(p,SR)
    return bank


def onset(y,c,refs,seed=71023):
    if not c:
        return y.copy()
    x = refs[c]
    a,b = CUT[c]
    if c in ('s','sh','f','p','t','k'):
        # Aperiodic excitation shaped by the donor's short-time spectrum.
        # Do not splice speech samples into the singer.
        p=x[round(a*SR):round(b*SR)]
        f,t,_,ref=segment(p)
        noise=np.random.default_rng(seed).normal(size=len(p))
        _,_,z,env=segment(noise)
        gate=np.clip((f-180)/420,0,1)
        burst=invert(z*np.exp(ref-env)*gate[:,None],len(p))
        scale=rms(y)/rms(x[round(b*SR):round((b+.095)*SR)])
        burst=taper(burst)*scale
        overlap=min(round(.034*SR),len(p)//2)
        mix=np.zeros(len(y)+len(p)-overlap)
        mix[:len(p)] = burst
        mix[len(p)-overlap:] += taper(y)
        return mix
    # For voiced consonants use only the time-varying *envelope* of speech.
    # Transfer that shape onto the singer's pulse train. No speech samples
    # are concatenated here. A 35 ms transition returns to the sung vowel.
    f,tx,_,template=segment(x)
    f,t,z,s=segment(y)
    length = (b-a)*1.38
    ix = np.flatnonzero(t<length+.035)
    zi = np.clip(np.rint((a+t[ix]/1.38)*SR/STRIDE).astype(int),0,len(tx)-1)
    ref = template[:,zi]
    center = (f>=100)&(f<4800)
    def core_level(g):
        return np.max(g[center],axis=0)
    target = ref-np.max(core_level(template[:,(tx>=b)&(tx<b+.08)]))
    source = s[:,ix]-np.median(core_level(s[:,(t>=.16)&(t<.35)]))
    w = np.clip((length+.035-t[ix])/.05,0,1)
    gain = np.clip(target-source,-5.5,4.0)
    for iteration in range(3):
        mod = z.copy()
        mod[:,ix] *= np.exp(gain*w[None,:])
        out = invert(mod,len(y))
        if iteration<2:
            actual = segment(out)[3][:,ix]-np.median(core_level(s[:,(t>=.25)&(t<.35)]))
            gain = np.clip(gain+.70*(target-actual),-5.5,4.0)
    return out


def edit(packet,palette,source='a',target='a',steps=0.,consonant='',refs=None):
    y = recolour(packet.render(steps),source,target,palette)
    if consonant:
        if refs is None:
            raise ValueError('onset reference required')
        y=onset(y,consonant,refs)
    return taper(y)*(.88/max(abs(y)))
