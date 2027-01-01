"""Audition held voices without splicing donor audio into the target."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import istft,stft
from scipy.ndimage import gaussian_filter1d

from ..data import BANKS, ONSETS, RATE, VOWELS
from ..model import CENTERS, FILTERS, FREQ, FFT, analyze
from ..train import write
from .derive import SEED,verified
from .vowels import edit

GRID = np.linspace(0,.72,37)
CS = ONSETS[1:]


def cue(x):
    u,z,shape = analyze(x)
    power = abs(z)**2
    stable = (u>=.48)&(u<=.83)
    ac = np.fft.irfft(power,axis=0)
    corr = np.clip(ac[56:310].max(0)/(ac[0]+1.e-12),0.,1.)
    level = 10*np.log10(power.sum(0)+1.e-12)
    def warp(mat):
        return np.array([np.interp(GRID,u,row-np.median(row[stable])) for row in mat])
    return np.vstack((warp(shape.T),warp([level,corr])))


def gestures(banks):
    if set(banks)!=set(BANKS[:2]):
        raise ValueError('use the two consonant banks only')
    z = np.array([[[cue(bank[c][v]) for v in VOWELS] for c in CS] for bank in banks.values()])
    # Median over vowel contexts, then equal mean across banks.
    return np.median(z,axis=2).mean(0)


def to_host(x,control,seed):
    # Retain a steady 540 ms section of the unseen vowel; excite unvoiced
    # intervals with independent noise filtered by the same desired envelope.
    start = round(.28*len(x))
    carrier = x[start:start+round(.54*RATE)]
    if len(carrier)!=round(.54*RATE):
        raise ValueError('insufficient host vowel')
    t,z = stft(carrier,**FFT)[1:]
    noise = stft(np.random.default_rng(seed).normal(size=len(carrier)),**FFT)[2]
    length = .255
    phase = t/length
    warp = np.stack([np.interp(phase,GRID,r) for r in control])
    strength = .5+.5*np.cos(np.pi*np.clip((phase-.32)/.35,0,1))
    # Difference to the periodicity of the sustained part indexes noise.
    mix = np.clip(-warp[-1]*1.8,0,1)*strength
    amp = np.clip(warp[-2]*strength,-42,5)
    target = warp[:-2]*strength
    ref = 10*np.log10(FILTERS @ (abs(z)**2)+1.e-13)
    ref -= ref.mean(axis=0)
    def wide(curve):
        return np.array([np.interp(FREQ,CENTERS,col) for col in curve.T]).T
    voiced = z*10**(np.clip(wide(target),-24,24)/20)
    noisy = noise*10**(np.clip(wide(ref+target),-40,35)/20)
    envelope = np.linalg.norm(z,axis=0)*10**(amp/20)
    def unit(v):
        return v/np.maximum(1.e-12,np.linalg.norm(v,axis=0))
    y = (unit(voiced)*np.sqrt(1-mix)+unit(noisy)*np.sqrt(mix))*envelope
    _,wave = istft(y,**FFT)
    ramp = np.minimum(np.arange(len(wave))/.006,np.arange(len(wave))[::-1]/.035)
    return wave*np.sin(.5*np.pi*np.clip(ramp/RATE,0,1))**2


def audition(out,label,examples,seed):
    order = np.random.default_rng(seed).permutation(len(examples))
    key, parts, offsets = [], [], []
    for i in order:
        *info,x = examples[i]
        if not np.isfinite(x).all() or max(abs(x))<=0:
            raise ValueError('invalid sample')
        pcm = np.rint(x*(.80*32767/np.abs(x).max())).astype('<i2')
        offsets.append([sum(map(len,parts)),len(pcm)])
        key.append([*info,sha256(pcm.tobytes()).hexdigest()])
        parts.extend([pcm,np.zeros(round(.52*RATE),dtype='<i2')])
    wavfile.write(out/(label+'.wav'),RATE,np.concatenate(parts))
    write(out/(label+'-key.json'),key)
    write(out/(label+'-offsets.json'),offsets)
    print(label,[round(sum(map(len,parts[:i*2]))/RATE,4) for i in range(0,len(order)+1,6)])


def run(root,out):
    data = verified(root)
    folds = json.loads((out/'folds.json').read_text())
    vowel = []
    for b in BANKS:
        x = data[b]['0' if b=='Martin' else 'm']['a']
        for t in 'eiou':
            for mode in ('fixed','family'):
                y = edit(x,folds['vowel'][b],'a',t,mode)
                vowel.append((b,mode,t,y))
    audition(out,'v',vowel,SEED+1)
    cues = gestures({b:data[b] for b in BANKS[:2]})
    mean = cues.mean(0)
    mask = np.zeros(len(CENTERS))
    for group in folds['consonant']['families']:
        mask[group['bins']] = group['transfer_gain']>0
    cons = []
    for v in 'ao':
        x = data['Martin']['0'][v]
        for c,full in zip(CS,cues):
            reduced = full.copy()
            reduced[:-2] = mean[:-2]+mask[:,None]*(full[:-2]-mean[:-2])
            for name,ctrl in [('pooled',full),('family',reduced)]:
                cons.append((v,name,c,to_host(x,ctrl,SEED+3+VOWELS.index(v))))
    audition(out,'c',cons,SEED+2)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
