"""Leave one bank out of the generator, grouping and all gate calibration."""
import json
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.io import wavfile

from .analysis import Engine,load,BANKS,save,RATE
from .fit import train
from .dynamics import dynamic_codes,variations
from .external import fresh,measures,validate_independence
from .score import scenarios
from .judge import Reader
from .rollback import generate


def run(root,out):
    tags=json.loads((out/'alignment.json').read_text())
    style=json.loads((out/'style.json').read_text())
    scores=list(scenarios())+list(fresh())
    rows,waves=load(root)
    audio={r['local']:x for r,x in zip(rows,waves)}
    e=Engine(out)
    report={}
    heard=[]
    for bank in BANKS:
        m=train(out,bank,dynamic_codes)
        fit=sorted(m.labels)
        test=sorted(n for n in tags if tags[n]['bank']==bank)
        def hashes(names):
            return [sha256(audio[n].tobytes()).hexdigest() for n in names]
        validate_independence(hashes(fit),hashes(test))
        train_reader=Reader([(m.labels[n],audio[n]) for n in fit])
        sigma=variations(m.labels,{n:np.load(out/(n+'.cep.npy')) for n in fit})
        outputs=[]
        waves_by_score=[]
        for i,s in enumerate(scores):
            b,clips=generate(e,m,s,style,sigma,50011+i,train_reader)
            outputs.append(b)
            waves_by_score.append(clips)
            level=b['selected']['kept'] or 'context'
            heard.append((bank,i,level,clips[level]))
        # Generator and comparisons frozen before the external reader sees its bank.
        pairs=[(tags[n],audio[n]) for n in test]
        reader=Reader(pairs)
        other=[{k:reader.score(x,s) for k,x in clips.items()} for clips,s in zip(waves_by_score,scores)]
        real=[]
        for i,(r,x) in enumerate(pairs):
            # Cache-independent reader fitted on the other whole recordings.
            loo=Reader(pairs[:i]+pairs[i+1:])
            real.append(dict(name=test[i],calibration=loo.score(x,r),
                    training_reader=train_reader.score(x,r),quality=measures(m,e,r,x)))
        report[bank]=dict(train=fit,test=test,hierarchy=m.report,predictions=outputs,judge=other,real=real)
        print(bank,len(fit),len(test),[v['selected']['kept'] for v in outputs],flush=True)
        save(out/'holdouts.json',report)
    key=[]
    for j,i in enumerate(np.random.default_rng(57013).permutation(len(heard))):
        bank,k,level,x=heard[i]
        wavfile.write(out/f'held{j}.wav',RATE,x)
        key.append([bank,k,level,sha256(x.tobytes()).hexdigest()])
    save(out/'held_key.json',key)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
