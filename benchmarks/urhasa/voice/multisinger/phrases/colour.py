"""Explore retaining individual training-bank colour in the continuous trajectory."""
from pathlib import Path
import sys
import json
from hashlib import sha256

import numpy as np
from scipy.io import wavfile
from .analysis import BANKS,Engine,save,load,RATE
from .score import scenarios
from .external import fresh
from .fit import Fit
from .dynamics import dynamic_codes
from .prosody import expressive
from .judge import Reader
from .rollback import inspect,probes
from .cepstra import SP,AP


class Colour:
    def __init__(self,pool,individual,balance):
        self.pool=pool
        self.individual=individual
        self.balance=balance

    def predict(self,s,mode,t):
        common=self.pool.predict(s,mode,t)
        local=self.individual.predict(s,mode,t)
        h=self.balance
        a=(1-h)*common+h*local
        # Shared timing for articulation and voiced decisions. A private bank
        # contributes envelope and noise features, with no recorded samples.
        a[:,SP+AP:]=common[:,SP+AP:]
        return a


def run(root,out):
    e=Engine(out)
    st=json.loads((out/'motion.json').read_text())
    style=json.loads((out/'style.json').read_text())
    tags=json.loads((out/'alignment.json').read_text())
    rows,waves=load(root)
    reader=Reader([(tags[r['local']],x) for r,x in zip(rows,waves)])
    d={n:np.load(out/(n+'.cep.npy')) for n in tags}
    model=Fit(tags,d,dynamic_codes,['context'])
    report={}
    for name in ['pooled',*BANKS]:
        local={k:r for k,r in tags.items() if r['bank']==name}
        m=model if not local else Colour(model,Fit(local,{k:d[k] for k in local},dynamic_codes,['context']),.74)
        report[name]=[]
        for i,s in enumerate(list(scenarios())+list(fresh())):
            x=expressive(e,m,s,style,st,51907+i,1.)
            if name=='pooled' and not np.array_equal(x,wavfile.read(out/f'ex-{i}-1.wav')[1]):
                raise ValueError('changed baseline')
            wavfile.write(out/f'{name}-{i}.wav',RATE,x)
            info=inspect(e,x,s,reader)
            ref=wavfile.read(out/f'take-{i}-context.wav')[1]
            audit,checks=probes(ref,x,s,info)
            report[name].append(dict(**info,**checks,passed=audit.passed))
        print(name,[row['passed'] for row in report[name]],flush=True)
    order=[(name,i) for name in report for i in range(5)]
    shuffle=[]
    for j,index in enumerate(np.random.default_rng(734452).permutation(len(order))):
        name,i=order[index]
        h=report[name][i]['digest']
        wavfile.write(out/f'colour{j}.wav',RATE,wavfile.read(out/f'{name}-{i}.wav')[1])
        shuffle.append((name,i,h))
    save(out/'colour.json',dict(report=report,order=shuffle))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
