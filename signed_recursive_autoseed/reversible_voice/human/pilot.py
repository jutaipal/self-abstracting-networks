"""Locked waveform, pitch, vowel and onset tests for human-first editing."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from scipy.signal import resample_poly, resample
from scipy.fft import dct
from scipy.io import wavfile
from .cycles import SR, pcm, RANKS, analysis, encode, Packet, keep_detail, restore
from .edit import sources, profiles, edit, VOWELS, RANK, WORDS, speech_examples, HERE, taper
from ..feedback import pitch
from ..model import frames
from ..speech_critic import Critic, VOWELS as PHONES, ONSETS

SHIFTS = (-3,0,4)
SEED = 71023


def save_table(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def dump(path,d):
    path.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')


def decimate(x):
    return resample_poly(x.astype(float),160,441)


def tone(x):
    return pitch(decimate(x))


def distance_feature(y):
    # Different smoothing, frame rate and coordinates from the edit dictionary.
    x=decimate(y)
    mid=len(x)//2
    z=frames(x[mid-2400:mid+2400],False).mean(0)
    return dct(z,norm='ortho')[1:15]


def compare(y,centers):
    d=np.linalg.norm(centers-distance_feature(y),axis=1)
    return VOWELS[int(d.argmin())]


def permute_score(rows):
    # Shuffle the meaning of all five targets together across all source tokens.
    # No independent-frame assumption.
    y=np.array([VOWELS.index(r['target']) for r in rows])
    result={}
    for key in ('nearest','asr'):
        preds=np.array([r[key] for r in rows])
        counts=(np.array(list(permutations(VOWELS)))[:,y]==preds).sum(1)
        result[key] = dict(correct=int(counts[0]),n=len(rows),
                           null_mean=float(counts.mean()),p=float((counts>=counts[0]).mean()))
    return result


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    bank=sources(root)
    palette=profiles(bank)
    refs=speech_examples(root/'speech')
    np.savez_compressed(out/'palette.npz',**palette)
    spec={c:hashlib.sha256(x.astype('<f8').tobytes()).hexdigest() for c,x in refs.items()}
    dump(out/'speech_hashes.json',spec)
    clips=[]
    held={}
    shifts=[]
    for v,items in bank.items():
        for j,(name,x) in enumerate(items):
            model=analysis(x)
            for k in RANKS:
                blob=encode(model,k)
                packet=Packet.load(blob)
                detail=keep_detail(x,blob)
                if not np.array_equal(restore(blob,detail),x):
                    raise AssertionError('roundtrip '+name)
                y=packet.render()
                snr=20*np.log10(np.linalg.norm(x/32768)/np.linalg.norm(x/32768-y))
                clips.append(dict(take=name,vowel=v,rank=k,bytes=x.nbytes,packet=len(blob),
                                  sidecar=len(detail),snr_db=snr,restore_mismatch=0))
                if j==3 and k==RANK:
                    held[v]=packet
                    if v=='a':
                        (out/'voice.npz').write_bytes(blob)
                        (out/'voice.delta').write_bytes(detail)
                if k!=RANK:
                    continue
                f=tone(x/32768)
                for shift in (-3,4):
                    ratio=2**(shift/12)
                    shifted=packet.render(shift)
                    baseline=resample(y,round(len(y)/ratio))
                    def err(a):
                        return 1200*np.log2(tone(a)/(f*ratio))
                    shifts.append(dict(take=name,semitones=shift,original_hz=f,
                        measured_hz=tone(shifted),cents=err(shifted),samples=len(shifted),
                        raw_samples=len(x),speed_samples=len(baseline),speed_cents=err(baseline)))
    save_table(out/'ladder.tsv',clips)
    save_table(out/'pitch.tsv',shifts)
    print('Restored',len(clips),'packets, measured',len(shifts),'shifts',flush=True)

    # Only the held-out takes supply the evaluation reference centroids.
    centers=np.stack([distance_feature(bank[v][-1][1]/32768) for v in VOWELS])
    critic=Critic(root/'acoustic',PHONES)
    real={v:critic(decimate(bank[v][-1][1]/32768)) for v in VOWELS}
    vowel_rows=[]
    for v,p in held.items():
        for semitones in SHIFTS:
            for u in VOWELS:
                y=edit(p,palette,v,u,semitones)
                vowel_rows.append(dict(source=v,target=u,steps=semitones,
                    nearest=compare(y,centers),asr=critic(decimate(y)),
                    no_edit=compare(p.render(semitones),centers),
                    cents=1200*np.log2(tone(y)/tone(p.render()))-100*semitones))
    critic.close()
    save_table(out/'vowels.tsv',vowel_rows)
    print('Completed vowel transfers',flush=True)
    rows=[]
    for v,phone in PHONES.items():
        judge=Critic(root/'acoustic',{k:c+' '+phone for k,c in ONSETS.items()})
        for step in SHIFTS:
            base=judge(decimate(edit(held['a'],palette,'a',v,step)))
            for c in ONSETS:
                y=edit(held['a'],palette,'a',v,step,c,refs)
                pred=judge(decimate(y))
                rows.append(dict(source='a',nucleus=v,steps=step,truth=c,pred=pred,
                                 no_onset=base,correct=int(pred==c)))
        judge.close()
    save_table(out/'onsets.tsv',rows)
    changes=[r for r in vowel_rows if r['source']!=r['target']]
    q=[r for r in clips if r['rank']==RANK]
    errors=abs(np.array([r['cents'] for r in shifts]))
    result = dict(seed=SEED,restored=len(clips),selected_rank=RANK,
        pcm_bytes=sum(r['bytes'] for r in q),packet_bytes=sum(r['packet'] for r in q),
        sidecar_bytes=sum(r['sidecar'] for r in q),
        pitch_median_cents=float(np.median(errors)),pitch_max_cents=float(errors.max()),
        changed_vowel=permute_score(changes),
        edit_pitch_median_cents=float(np.median([abs(r['cents']) for r in changes])),
        edit_pitch_max_cents=float(np.max([abs(r['cents']) for r in changes])),
        raw_speech_critic=real,
        onset_correct=sum(r['correct'] for r in rows),
        onset_n=len(rows),no_onset_correct=sum(r['truth']==r['no_onset'] for r in rows),
        onset_hits={c:sum(r['correct'] for r in rows if r['truth']==c) for c in ONSETS},
        per_shift={str(k):permute_score([r for r in changes if r['steps']==k]) for k in SHIFTS})
    dump(out/'metrics.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.out)
