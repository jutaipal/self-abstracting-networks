"""Run a single, isolated one-example episode. Only needs source terms."""
import argparse
import json
from pathlib import Path

import numpy as np

from san.hasa.urhasa.terms import extend,evaluate
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from tables import compose,Partition,Library
from writer_audit import compile_all,executable


def one(bank,x,y,freq,mixer=None,mode='random'):
    # Discard all metadata, including baseline evaluation records.
    sources = {'learned':bank['learned']}
    space = compose(sources,freq,mode)
    partition = Partition(space.outputs(np.asarray(x,dtype=np.int64),mode),space.mass,mixer)
    ids,probs = partition.answer(y,'off' if mixer is None else 'on')
    status = ('unsupported' if not len(ids) else
              'ambiguous' if len(ids)>1 else 'unique within grammar')
    record = dict(status=status,count=len(ids),candidates=ids.tolist(),
                  probabilities=probs.tolist())
    if len(ids)!=1:
        return record,None
    # Only now compile the single surviving prediction. No target or test
    # inputs are available to this program.
    sub = Library(space.coeff[ids],space.mass[ids],[space.paths[int(ids[0])]])
    lang,(term,),attempts = compile_all(sources,sub)
    if len(space.paths[int(ids[0])][0])!=6:
        record.update(status='existing function')
        return record,None
    bits,run = executable(lang,term)
    record.update(term=term,code=bits,attempts=attempts)
    return record,run


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bank')
    parser.add_argument('x',type=int,nargs=3)
    parser.add_argument('y',type=int)
    parser.add_argument('--red',action='store_true')
    args = parser.parse_args()
    db = json.loads(Path('results/strict_frozen.json').read_text())
    mx = ContinuousKantorovichMixResult(**db['mixers']['random']) if args.red else None
    rec,_ = one(db['banks'][args.bank],args.x,args.y,np.ones(6)/6,mx)
    print(json.dumps(rec,indent=2))
