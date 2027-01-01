"""Data manifests for sound-only discovery and independent labelled evaluation."""
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from math import gcd

# All words in a row share the approximate rhyme. No test word in training.
ONSETS = ("l", "r", "m", "w")
WORDS = {
    'train': ('late rate mate wait', 'low row mow woe', 'lee re me we',
              'lane rain main wane', 'lie rye my why', 'led red med wed',
              'lake rake make wake', 'loom room moon womb'),
    'dev': ('leaf reef meef weef', 'lean ream mean wean'),
    'test': ('law raw ma wah', 'light right might white',
             'lock rock mock wok', 'lid rid mid wid'),
}
VOICES = {'train': ('awb', 'rms'), 'dev': ('awb', 'rms'), 'test': ('slt', 'kal16')}
SINGERS = {'train': 'f1 f2 f3 f4 m1 m2 m3 m4 m5 m6',
           'dev': 'f5 f6 m7 m8', 'test': 'f7 f8 f9 m9 m10 m11'}
VS_COMMIT = 'c48ab544e94e9788fec11be52b365026bb4a017c'
BOX_COMMIT = '77248fc69fd93c40a69d49c0cade4144c5d7a9f4'


def read(path, rate=16000):
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError(f"expected mono int16 PCM: {path}")
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float) / 32768
    if sr != rate:
        d = gcd(sr, rate)
        x = resample_poly(x, rate // d, sr // d)
    if len(x) < rate * .03 or np.max(np.abs(x)) < 1e-6:
        raise ValueError(f"short or silent: {path}")
    return x


def prepare(root, task):
    root = Path(root)
    seen = set()
    rows = []
    def append(path, label, group, speaker):
        x = read(path)
        sha = hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
        if sha in seen:
            raise ValueError(f"duplicate audio: {path}")
        seen.add(sha)
        rows.append(dict(split=split, speaker=speaker, group=group, label=label,
                         path=str(path.relative_to(root)), pcm_sha256=sha))
    for split in ('train', 'dev', 'test'):
        if task == 'vowel':
            for singer in SINGERS[split].split():
                for vowel in 'aeiou':
                    sex = 'male' if singer[0] == 'm' else 'female'
                    append(root/'vs'/'voicebanks'/sex/singer/(vowel+'.wav'), vowel, singer, singer)
        elif task == 'onset':
            for voice in VOICES[split]:
                for rhyme in WORDS[split]:
                    for onset, word in zip(ONSETS, rhyme.split(), strict=True):
                        path = root/'flite'/voice/(word+'.wav')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','lavfi',
                                        '-i',f'flite=text={word}:voice={voice}',
                                        '-ac','1','-ar','16000','-c:a','pcm_s16le',str(path)],check=True)
                        append(path, onset, voice+'_'+rhyme.split()[0], voice)
        else:
            raise ValueError(task)
    names = {s:{Path(r['path']).stem for r in rows if r['split']==s} for s in SINGERS}
    if task == 'onset':
        assert not (names['test'] & (names['train'] | names['dev']))
    assert not {r['speaker'] for r in rows if r['split']=='test'} & {
        r['speaker'] for r in rows if r['split']!='test'}
    return rows


def box_atlas(root, extract):
    old = Path(__file__).resolve().parents[1]/'results'
    names = json.loads((old/'self_extracted_vocal_atlas.json').read_text())['sung_files']
    new = json.loads((old/'self_extracted_vocal_atlas_v4.json').read_text())
    by_vowel = {}
    hashes = {}
    for name in names:
        path = Path(root)/'box/data/voices/martin/voyels/exports/mono'/name.removeprefix('sung_')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        x = read(path,44100)
        x /= abs(x).max()
        x = x[int(.22*len(x)):int(.78*len(x))]
        v = path.name.split('-')[1]
        by_vowel.setdefault(v,[]).append(np.median(
            [extract(x[t:t+2048]) for t in range(0,len(x)-2048,1024)],0))
    means = np.stack([np.median(by_vowel[k],0) for k in ('a','e','i','o','ou','u')]).astype(float)
    target = np.stack([new['vowel_log_env_48'][k] for k in ('ah','eh','iy','oh','oo','uu')])
    result = np.round(np.clip(means.mean(0)+1.28*(means-means.mean(0)),-3.2,2.2),5)
    return dict(files=hashes, equal=int((target==result).sum()), total=target.size,
                max_abs=float(np.max(abs(target-result))))
