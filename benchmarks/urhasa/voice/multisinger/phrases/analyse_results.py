"""Reconcile the fixed, paired comparisons and listening votes."""
import json
from pathlib import Path
from hashlib import sha256
from itertools import product
import sys
import numpy as np
from scipy.io import wavfile
from .analysis import HERE,save
from .fit import MODES


def read(p):
    return json.loads(p.read_text())


def totals(rows):
    return {k:sum(x[k] for x in rows) for k in ('onset','vowel','both','n')}


def matched(a,b,keys):
    # Paired sign randomisation of the error difference as whole consonant
    # blocks, preserving all timing, takes and vowels within the same row.
    delta=np.array(b)-a
    z=np.array([delta[np.array(keys)==k].sum() for k in sorted(set(keys))])
    signs=np.array(list(product([-1,1],repeat=len(z))))
    return dict(mean_gain=float(np.mean(delta)),groups=len(z),positive=int((z>0).sum()),
                numerator=int(np.sum((signs@z)>=z.sum()-1.e-9)),denominator=len(signs))


def run(out):
    x=read(out/'external.json')
    rows=x['render']
    modes=list(rows[0]['states'])
    summary={}
    for name,record in x['external'].items():
        z=record['observed']
        m={}
        for k in [*MODES,'wrong']:
            m[k]={key:float(np.mean([r['quality'][k][key] for r in z])) for key in z[0]['quality'][k]}
        primary=[row['selected']['kept'] or 'context' for row in rows]
        q={k:totals([r[k] for r in record['predictions']]) for k in modes}
        q['review_panel']=totals([r[k] for r,k in zip(record['predictions'],primary)])
        def loss(k):
            return np.array([r['quality'][k]['local_db'] for r in z])
        keys=[r['cv'][0][0] for r in z]
        summary[name]=dict(real=totals([r['calibration'] for r in z]),
                    real_by_training=totals([r['training_readout'] for r in z]),new=q,
                    supported=sum(cv[0] in record['inventory'] for s in x['scores'] for cv in s['cv']),
                    means=m,paired={k:matched(loss('context'),loss(k),keys)
                                   for k in ['label','group','wrong','vowel']})
    detail={}
    for k in modes:
        parts=[z['states'][k] for z in rows]
        detail[k]=dict(reader=totals([r['acoustic'] for r in parts]),notes=sum(r['pitch']['hits'] for r in parts))
    ballots={}
    for j,((i,k,h),(vote,note)) in enumerate(zip(read(out/'audition.json'),read(HERE/'votes.json')['votes'],strict=True)):
        pcm=wavfile.read(out/f'play{j}.wav')[1]
        if sha256(pcm.tobytes()).hexdigest()!=h or rows[i]['states'][k]['digest']!=h:
            raise ValueError('playback receipt')
        if k in ('context','full'):
            k='review_panel'
        target=x['scores'][i]['cv']
        trans=vote.split()
        d=ballots.setdefault(k,dict(phrases=0,whole_correct=0,syllables=0,correct=0))
        d['phrases']+=1
        d['whole_correct']+=int(target==trans)
        d['syllables']+=len(target)
        d['correct']+=sum(a==b for a,b in zip(target,trans,strict=True))
    result=dict(banks=summary,scores=detail,listening=ballots,
                kept=[r['selected']['kept'] for r in rows],pitch_only=[r['pitch_only']['kept'] for r in rows])
    save(out/'summary.json',result)
    print(result['scores'],ballots)
    print({k:r['paired'] for k,r in summary.items()})


if __name__=='__main__':
    run(Path(sys.argv[1]))
