"""Single-question learner. No simulator, scoring targets or grammar oracle."""
import argparse
import json
from pathlib import Path

import numpy as np

from san.hasa.urhasa.abstract import Code,Program
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.terms import ports,extend,evaluate
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from search import Catalogue,Response,choose

ROOT = Path(__file__).resolve().parent/'results'


class Learner:
    def __init__(self,source,grammar,calibration):
        self.cat = Catalogue(source,3)
        self.raw,self.prior = self.cat.grammar(grammar)
        self.mixer = {k:ContinuousKantorovichMixResult(**r['mix'])
                      for k,r in calibration.items()}

    def ask(self,pool):
        return choose(self.cat,self.prior,np.asarray(pool))

    def answer(self,point,label,mode='random',red=False):
        pred = self.cat.predict(np.asarray([point],dtype=np.int64))[0]
        if mode=='bit':
            pred = pred>0
        result = Response(pred,self.prior,self.mixer[mode])
        weights = result.weights['on' if red else 'off']
        compatible = np.flatnonzero((pred==label)&(weights>0))
        status = {0:'unsupported',1:'unique in learned grammar'}.get(len(compatible),'ambiguous')
        record = dict(status=status,count=len(compatible))
        if not len(compatible):
            return record,None
        rank = compatible[np.argsort(-weights[compatible],kind='stable')]
        record['top_probability'] = float(weights[rank[0]])
        if len(compatible)!=1:
            return record,None
        j = np.flatnonzero((self.cat.codes==rank[0])&(self.raw>0))[0]
        t = self.cat.trees[j]
        code = Code(self.cat.lang)
        api = Language('API',(Op('apply',3,lambda *_:None),))
        bits = code.encode(Program((t,),(('@0',*range(ports(t))),)),api)
        program = code.decode(bits,api,self.cat.lang)
        env = extend(self.cat.lang,program.definitions)
        record.update(term=t,code=bits)
        return record,lambda *xs:evaluate(program.rules[0],xs,env)


def load(seed,world):
    bank = json.loads((ROOT/'fit.json').read_text())[str(seed)]
    cal = json.loads((ROOT/'calibration.json').read_text())
    return Learner(bank['source'],bank['worlds'][world]['full'],cal['modes'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('world',type=int,choices=(0,1))
    p.add_argument('inputs',nargs=3,type=int)
    p.add_argument('answer',type=int)
    p.add_argument('--red',action='store_true')
    args = p.parse_args()
    learner = load(args.seed,args.world)
    print(json.dumps(learner.answer(args.inputs,args.answer,red=args.red)[0],indent=2))
