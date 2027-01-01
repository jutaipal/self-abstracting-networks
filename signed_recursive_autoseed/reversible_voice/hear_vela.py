"""Two fixed-pitch diagnostic voice samples. No music or accompaniment."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .feedback import engine
from .vela import Vela, VOWELS, LEXICON, CONSONANTS


def comparison(path):
    rate = 44100
    bank = Vela.load()
    clips = []
    for control in [bank.rollback(),bank]:
        synth = engine(control)
        for c,v in [('',v) for v in VOWELS]+[(c,'a') for c in CONSONANTS]:
            audio = synth.synthesize_note(55,.43,lyric=c+'a' if c else '',
                                          vowel=LEXICON[v],choir_width=0,
                                          vibrato_cents=0,seed=78209)[0]
            if not np.isfinite(audio).all() or abs(audio).max()<.01:
                raise ValueError('silent or non-finite output')
            clips += [audio,np.zeros(round(.16*rate))]
        clips.append(np.zeros(round(.85*rate)))
    y=np.concatenate(clips[:-2])
    wavfile.write(path,rate,np.rint(y*(30000/abs(y).max())).astype('<i2'))
    print(f'{len(y)/rate:.2f} seconds. SHA-256 {sha256(Path(path).read_bytes()).hexdigest()}')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    comparison(p.parse_args().output)
