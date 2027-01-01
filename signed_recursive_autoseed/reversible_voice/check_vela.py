"""Frozen, post-fit evaluation against external speech models and real recordings."""
import argparse
import csv
from hashlib import sha256
from itertools import permutations
from math import gcd
from pathlib import Path
import wave
import numpy as np
from scipy.signal import resample_poly

from .feedback import write, engine, pitch, envelope, loss, utter, CORE, DB, HERE
from .vela import Vela, CONSONANTS, VOWELS
from .speech_critic import Critic, ONSETS, VOWELS as PHONES
from .controls import Controls
from .data import read

BANKS = HERE/'vela_results'
SEEDS = (78161,78163)
PITCHES = (50,57,64)
SPEAKERS = ('male','female')


def variants():
    bank = Vela.load()
    doubled = Controls({k:v*2 for k,v in bank.base.onsets.items()},bank.base.vowels)
    return {'v4':None,'prior':bank.base,'boost':doubled,
            'source':bank.rollback(keep_source=True),
            'shared':Vela.load(BANKS/'shared.json'),
            'spectral_only':Vela.load(BANKS/'spectral_only.json'),
            'no_motion':bank.rollback(len(bank.rounds),0,keep_source=True),
            'vela':bank}


def external_audio(path):
    with wave.open(str(path),'rb') as f:
        if f.getsampwidth()!=2:
            raise ValueError(path)
        sr = f.getframerate()
        y = np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,f.getnchannels())
        x = y.mean(1)/32768
    d = gcd(16000,sr)
    return resample_poly(x,16000//d,sr//d)


def score_blocks(d):
    # Same nuisance pitch across all candidate vowels for each human token.
    # Null assignment of vowel identities independently within each speaker.
    n = len(VOWELS)
    perms = np.array(list(permutations(range(n))))
    cols = np.arange(n)
    errors = np.array([a[cols,cols] for a in d])
    p = [a[cols,perms].mean(1) for a in d]
    null = (p[0][:,None]+p[1][None,:])/2
    return dict(rmse_db=float(errors.mean()),by_speaker_db=errors.mean(1).tolist(),
                nearest=int((d.argmin(2)==cols).sum()),max_db=float(errors.max()),
                perm_tail=float((null<=errors.mean()+1e-10).mean()))


def compare_external(root,out,systems,legacy=False):
    info=[]
    for speaker in SPEAKERS:
        for v in VOWELS:
            path = root/'external'/f'{v.upper()}_{speaker}.wav'
            x = external_audio(path)
            info.append(dict(speaker=speaker,vowel=v,sha256=sha256(path.read_bytes()).hexdigest(),
                             hz=pitch(x,legacy=legacy),reference=envelope(x).tolist()))
    write(out/'reference.json',info)
    report={}
    for variant,controller in systems.items():
        if variant in ('boost','no_motion'):
            continue  # identical on bare vowels to prior and Vela, respectively
        synth = engine(controller)
        mats = []
        for token in info:
            distances = []
            for v in VOWELS:
                output = envelope(utter(synth,v,token['hz'],seed=SEEDS[0]))
                distances.append(loss(output-token['reference']))
            mats.append(distances)
        d = np.array(mats).reshape(2,5,5)
        report[variant]=dict(**score_blocks(d),distance_matrix=d.tolist())
        print(variant,'external dB, nearest',report[variant]['rmse_db'],report[variant]['nearest'],flush=True)
        write(out/'external.json',report)
    return report


def store_rows(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def recognize(root,out,systems):
    folder = root/'acoustic'
    write(out/'critic_hashes.json',{p.name:sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(folder.iterdir()) if p.is_file()})
    onset = {v:Critic(folder,{k:f'{c} {phone}' for k,c in ONSETS.items()})
             for v,phone in PHONES.items()}
    vowel = Critic(folder,PHONES)
    controls = []
    for speaker in ('slt','kal16'):
        for c,word in zip(CONSONANTS,('law','raw','ma','wah'),strict=True):
            pred = onset['a'](read(root/'flite'/speaker/(word+'.wav')))
            controls.append(dict(speaker=speaker,word=word,truth=c,predicted=pred))
    store_rows(out/'positive.tsv',controls)
    rows=[]
    stats={}
    for name in ('v4','prior','boost','no_motion','vela'):
        synth = engine(systems[name])
        for midi in PITCHES:
            for seed in SEEDS:
                for v in VOWELS:
                    for c in ('',*CONSONANTS):
                        x=utter(synth,v,440*2**((midi-69)/12),c,seed)
                        y = onset[v](x) if c else vowel(x)
                        rows.append(dict(model=name,midi=midi,seed=seed,vowel=v,
                                         task='onset' if c else 'vowel',truth=c or v,
                                         predicted=y,correct=int((c or v)==y)))
        stats[name]={}
        for task in ('onset','vowel'):
            take=[r for r in rows if r['model']==name and r['task']==task]
            stats[name][task]=dict(n=len(take),hits=sum(r['correct'] for r in take),
                reject=sum(r['predicted']=='-' for r in take),
                pitch_hits=[sum(r['correct'] for r in take if r['midi']==m) for m in PITCHES],
                class_hits={c:sum(r['correct'] for r in take if r['truth']==c)
                            for c in (CONSONANTS if task=='onset' else VOWELS)})
        print(name,stats[name],flush=True)
        store_rows(out/'asr.tsv',rows)
        write(out/'asr.json',stats)
    for c in [*onset.values(),vowel]:
        c.close()


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--legacy-pitch',action='store_true')
    ap.add_argument('--vowels-only',action='store_true')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    systems=variants()
    compare_external(args.data,args.out,systems,args.legacy_pitch)
    if not args.vowels_only:
        recognize(args.data,args.out,systems)
