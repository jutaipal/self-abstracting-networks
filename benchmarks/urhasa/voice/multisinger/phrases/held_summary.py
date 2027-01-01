"""Check panel membership, fit separation and every listening receipt."""
from pathlib import Path
import sys
from hashlib import sha256
from scipy.io import wavfile
import numpy as np
from .analysis import HERE,save,BANKS
from .analyse_results import read,totals


def run(out):
    held=read(out/'holdouts.json')
    records=read(out/'alignment.json')
    key=read(out/'held_key.json')
    played=read(HERE/'held_votes.json')['votes']
    scores=read(out/'generation.json')['scores']
    if set(held)!=set(BANKS) or len(key)!=15:
        raise ValueError('incomplete panel')
    judged={}
    for j,((bank,i,mode,h),(text,note)) in enumerate(zip(key,played,strict=True)):
        samples=wavfile.read(out/f'held{j}.wav')[1]
        entry=held[bank]['predictions'][i]
        if (entry['selected']['kept'] or 'context')!=mode or h!=entry['states'][mode]['digest']:
            raise ValueError('assignment mismatch')
        if sha256(samples.tobytes()).hexdigest()!=h or (bank,i) in judged:
            raise ValueError('bad listening receipt')
        judged[bank,i]=text.split()==scores[i]['cv']
    report={}
    for name in BANKS:
        r=held[name]
        if (set(r['test'])!={k for k,v in records.items() if v['bank']==name}
                or set(r['train'])!=set(records)-set(r['test'])):
            raise ValueError('leakage')
        y=r['predictions']
        levels=[row['selected']['kept'] for row in y]
        assessed=[row['states'][k or 'context'] for row,k in zip(y,levels)]
        external=[row[k or 'context'] for row,k in zip(r['judge'],levels)]
        error={}
        for m in ('vowel','group','label','full','context','wrong'):
            error[m]=dict(local=float(np.mean([row['quality'][m]['local_db'] for row in r['real']])),
                          global_db=float(np.mean([row['quality'][m]['global_db'] for row in r['real']])))
        report[name]=dict(train=len(r['train']),test=len(r['test']),levels=levels,
            groups=len(r['hierarchy']['leaf_counts'][0]),on_real=totals([a['calibration'] for a in r['real']]),
            on_generated=totals(external),by_training=totals([a['acoustic'] for a in assessed]),
            pitches=sum(a['pitch']['hits'] for a in assessed),listened=sum(judged[name,i] for i in range(5)),
            errors=error)
    save(out/'held_summary.json',report)
    print(report)


if __name__=='__main__':
    run(Path(sys.argv[1]))
