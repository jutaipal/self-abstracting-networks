"""Development set. All available banks, in-sample reader and no generalisation claims."""
from pathlib import Path
import json
import sys
from scipy.io import wavfile
import numpy as np

from .analysis import Engine,save,load,RATE
from .score import scenarios
from .fit import Fit,transitions
from .dynamics import dynamic_codes,variations
from .rollback import generate
from .judge import Reader


def run(root,out):
    e=Engine(out)
    style=json.loads((out/'style.json').read_text())
    tags=json.loads((out/'alignment.json').read_text())
    rows,waves=load(root)
    reader=Reader([(tags[r['local']],x) for r,x in zip(rows,waves)])
    d={n:np.load(out/(n+'.cep.npy')) for n in tags}
    sigma=variations(tags,d)
    _,first=transitions(tags,d)
    m=Fit(tags,d,dynamic_codes)
    report=dict(original=first,dynamic=m.report,phrases=[])
    for j,s in enumerate(scenarios()):
        r,clips=generate(e,m,s,style,sigma,50011+j,reader)
        report['phrases'].append(r)
        print(j,r['selected']['kept'],r['pitch_only']['kept'],[(k,v['acoustic']['both'],v.get('failed')) for k,v in r['states'].items()],flush=True)
        for k,x in clips.items():
            wavfile.write(out/f'dev-{j}-{k}.wav',RATE,x)
    save(out/'development.json',report)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
