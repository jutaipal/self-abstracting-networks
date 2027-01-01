"""Second-stage intervention. New synthesis settings, same speech recognizer."""
import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from .feedback import write, engine
from .speech_critic import Critic, ONSETS, VOWELS
from .check_vela import store_rows
from .vela import Vela, LEXICON, CONSONANTS

# Fixed before evaluating the rollback. One fresh noise seed, 160 paired settings.
PITCHES = (52,55,60,62)
DURATIONS = (.32,.64)
SEED = 79307


def motion_only(bank):
    return bank.rollback(onsets=len(bank.motion))


def render(synth,midi,duration,key,c):
    y = synth.synthesize_note(midi,duration,lyric=c+'a' if c else '',
                              vowel=LEXICON[key],choir_width=0,
                              vibrato_cents=0,seed=SEED)[0]
    return resample_poly(y,160,441)


def summarize(rows):
    result = {}
    for variant in ('prior','motion','full'):
        cases = [r for r in rows if r['variant']==variant]
        if not cases:
            continue
        correct = lambda a: sum(r['truth']==r['prediction'] for r in a)
        result[variant]=dict(n=len(cases),correct=correct(cases),
            rejections=sum(r['prediction']=='-' for r in cases),
            by_pitch={k:correct(r for r in cases if r['pitch']==k) for k in PITCHES},
            by_duration={k:correct(r for r in cases if r['duration']==k) for k in DURATIONS},
            by_class={k:correct(r for r in cases if r['truth']==k) for k in CONSONANTS})
        base = [r for r in rows if r['variant']=='prior']
        keys = ('pitch','duration','vowel','truth')
        assert all(all(a[k]==b[k] for k in keys) for a,b in zip(cases,base,strict=True))
        y = np.array([r['truth'] for r in cases])
        pred = np.array([r['prediction'] for r in cases])
        old = np.array([r['prediction'] for r in base])
        # Same global permutation for every repeated condition of a phoneme.
        # This is a negative control for class correspondence, not a population CI.
        mapped = np.array(list(permutations(CONSONANTS)))[:,[CONSONANTS.index(c) for c in y]]
        null = (mapped==pred).sum(1)
        result[variant].update(won=int(((y==pred)&(y!=old)).sum()),
            lost=int(((y!=pred)&(y==old)).sum()),permuted_counts=null.tolist(),
            permutation_tail=float(np.mean(null>=(y==pred).sum())))
    return result


def run(folder,out):
    bank = Vela.load()
    models = {'prior':bank.rollback(),'motion':motion_only(bank),'full':bank}
    critics = {v:Critic(folder,{k:f'{c} {phone}' for k,c in ONSETS.items()})
               for v,phone in VOWELS.items()}
    rows = []
    out.mkdir(parents=True,exist_ok=True)
    for name,controller in models.items():
        synth = engine(controller)
        for m in PITCHES:
            for d in DURATIONS:
                for v,critic in critics.items():
                    for c in CONSONANTS:
                        y = render(synth,m,d,v,c)
                        p = critic(y)
                        rows.append(dict(variant=name,pitch=m,duration=d,seed=SEED,
                                         vowel=v,truth=c,prediction=p))
        report = summarize(rows)
        write(out/'transfer.json',report)
        store_rows(out/'transfer.tsv',rows)
        print(name,report[name],flush=True)
    for critic in critics.values():
        critic.close()


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--acoustic',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    run(args.acoustic,args.out)
