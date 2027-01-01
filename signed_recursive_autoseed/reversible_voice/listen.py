"""Isolated diagnostic utterances. No song, no musical accompaniment."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from ..hasa_singer import HASASingingEngine, SR
from .controls import Controls


def render(bank, out):
    audio = []
    for controller in [None,Controls.load(bank)]:
        engine = HASASingingEngine(learned_voice=controller, numpy_inference=True)
        for token in ('la','ra','ma','wa'):
            x = engine.synthesize_note(57,.54,lyric=token,choir_width=0,
                                       vibrato_cents=0,seed=2027)[0]
            audio.extend([x,np.zeros(round(.24*SR))])
        audio.append(np.zeros(round(.75*SR)))
    y = np.concatenate(audio[:-2])
    assert np.isfinite(y).all() and abs(y).max()>.01
    wavfile.write(out,SR,np.rint(y*(30000/abs(y).max())).astype('<i2'))
    print(f'{len(y)/SR:.2f} s, SHA-256 {hashlib.sha256(Path(out).read_bytes()).hexdigest()}')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--bank', type=Path,default=Path(__file__).with_name('results')/'bank.json')
    args = ap.parse_args()
    render(args.bank,args.output)
