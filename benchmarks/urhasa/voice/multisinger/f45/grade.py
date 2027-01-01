"""Post hoc semantic checks only after the two detectors and decisions are frozen."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy.io import wavfile

from san.hasa import Contrast, DetailPacket, audit_contrasts, backtrack_perceptual, f45_check
from san.hasa.urhasa.f45 import LocalContrast
from ..data import BANKS, ONSETS, VOWELS, RATE
from ..sharing import joint
from ..train import write
from .detect import BASE, bank_arrays, trace

LOCK = '1ea1b2e4bd0ed490fcb6a57be72a010f7e3044af22d644be99aeaa29e9a2a592'


def alignment(a,b):
    # Within each vowel remove the across-onset mean. Average over vowels.
    # Compare the six matched onset patterns using cosine of flattened arrays.
    def signatures(x):
        z = x.reshape(6,5,-1)
        s = (z-z.mean(axis=0)).mean(axis=1)
        if np.linalg.norm(s)==0:
            raise ValueError('empty signature')
        return s/np.linalg.norm(s)
    u,v = signatures(a),signatures(b)
    order = np.array(list(permutations(range(6))))
    return (u[None]*v[order]).sum(axis=(1,2))


def semantics(panels,model):
    w = 64//model.bins
    chosen = np.zeros(64,dtype=bool)
    chosen[w*model.index:w*(model.index+1)] = True
    # Group all five vowels from a row. Remove the five no-request controls.
    x = [panels[b][0][len(VOWELS):] for b in BANKS[:2]]
    loc,rest = [alignment(*[np.median(z[:,keep],axis=1) for z in x])
                for keep in (chosen,~chosen)]
    diff = loc-rest
    return {k:dict(observed=float(v[0]),upper_rank=int((v>=v[0]).sum()),
                   permutations=len(v),p=float(np.mean(v>=v[0])))
            for k,v in [('selected',loc),('remainder',rest),('difference',diff)]}


def excerpts(folder):
    result = []
    key = json.loads((BASE/'audit-key.json').read_text())
    for j,(*_,h,n) in enumerate(key):
        if j%6==0:
            sr,w = wavfile.read(folder/f'check-{j//6:02d}.wav')
            i = 0
        pcm = w[i:i+n].tobytes()
        if sr!=RATE or sha256(pcm).hexdigest()!=h:
            raise ValueError('different audio')
        result.append(pcm)
        i += n+round(.54*sr)
    return result


def rollback(cases,waves,models):
    def difference(a,b):
        return (np.frombuffer(a,np.uint8)^np.frombuffer(b.rjust(len(a),b'\0'),np.uint8)).tobytes()
    def restore(live,detail):
        return difference(zlib.decompress(detail),live)
    def features(pcm):
        return trace(np.frombuffer(pcm,'<i2').astype(float)/32768)
    results = []
    for i,r in enumerate(cases):
        if r['group']!='prior_cv':
            continue
        j, = [k for k,s in enumerate(cases) if s['group']=='mute'
              and s['bank']==r['bank'] and s['intended']==r['intended']]
        a,b = waves[i],waves[j]
        packet = DetailPacket('half',b,zlib.compress(difference(a,b)))
        if restore(b,packet.detail)!=a:
            raise ValueError('restoration failure')
        rule = models[r['bank']]
        # Only the frozen position & cutoff see audio. No transcript determines
        # the contrast. The old vowel vote is replayed separately for comparison.
        def evaluate(live):
            if not rule.supported or rule.deficit(features(a)):
                return None  # unreliable starting point
            return audit_contrasts([Contrast('retention',features(a),features(live),False)],
                                   rule.measure,lambda m:m<rule.threshold,
                                   required=['retention'])
        def pass_level(checks,listener):
            trial = backtrack_perceptual(a,[packet],restore=restore,listen=listener,
                                         invariants=checks)
            return trial.trace[0].outcome
        old = lambda _:cases[j]['vowel']
        guard = {'F45':f45_check(evaluate)}
        results.append(dict(before=i,after=j,old=pass_level({},old),
                            guard=pass_level(guard,lambda _:True),both=pass_level(guard,old)))
    return results


def run(root,folder,out):
    buf = (out/'predictions.json').read_bytes()
    if sha256(buf).hexdigest()!=LOCK:
        raise ValueError('expected frozen prediction bytes')
    pred = json.loads(buf)
    evidence = joint.run(folder)
    if evidence != json.loads((BASE/'joint.json').read_text()):
        raise ValueError('stale votes')
    cases = evidence['cases']
    panels = bank_arrays(root)
    results = {}
    models = {}
    for b in BANKS[:2]:
        data = pred[b]
        other = data['test']
        model = LocalContrast.from_dict(data['models']['fit'])
        models[other] = model
        table = {}
        for group in ('original','bare','prior_cv','mute','synth'):
            rows = [(j,r,det) for j,(r,(_,det)) in enumerate(zip(cases,data['audition'],strict=True))
                    if r['group']==group and (group=='synth' or r['bank']==other)]
            table[group] = dict(n=len(rows),flags=sum(v is True for _,_,v in rows),
                abstained=sum(v is None for _,_,v in rows),
                bad_attack_flagged=sum(v is True and not r['attack'] for _,r,v in rows),
                bad_attack=sum(not r['attack'] for _,r,v in rows),
                ids=[j for j,_,_ in rows],flag_ids=[j for j,_,v in rows if v is True])
        opp = data['opposite']
        # Loader order is row-major. Only here is row identity revealed.
        if len(opp)!=len(ONSETS)*len(VOWELS) or ONSETS[0]!='':
            raise ValueError('wrong verification panel')
        counts = {c or '-':sum(v is True for _,v in opp[i*5:i*5+5])
                  for i,c in enumerate(ONSETS)}
        results[b] = dict(test=other,held_flags=counts,by_group=table,
                          semantics=semantics(panels,model))
        print(b,counts,'semantic alignment',results[b]['semantics'])
    results['rollback'] = rollback(cases,excerpts(folder),models)
    results['predictions_sha256'] = LOCK
    write(out/'grading.json',results)
    print('old accepted, guard failed, guard missing, joint accepted',
          [sum(r[k]==v for r in results['rollback']) for k,v in
           [('old','accepted'),('guard','failed F45'),('guard','missing F45'),('both','accepted')]])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
