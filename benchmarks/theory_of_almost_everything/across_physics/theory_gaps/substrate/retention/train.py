"""Fit, commit and freeze only from development recordings."""
import json
from pathlib import Path
import sys
import numpy as np
import experiment as ex
import codec as co


def write(folder,name,data):
    (folder/name).write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')


def fit(folder,out):
    names,run,x,y=ex.records(folder,'train')
    model=ex.select(x,y)
    write(out,'model.json',model)
    info=dict(names=names,rows=len(x),targets={})
    for key,target in [('angle',y[:,None]),('delay',np.column_stack([y,x[:,1]]))]:
        book,data=co.fit(x,target,model)
        data['sensors']=co.need(x,target)
        info['targets'][key]=data
        write(out,key+'.json',book)
    write(out,'bounds.json',info)
    # Full model selection is repeated after shifting each training recording.
    null=[]
    for seed in range(ex.SEED,ex.SEED+39):
        z,offset=ex.shifts(y,run,seed)
        shifted=ex.select(x,z)
        _,lo,hi,_=ex.envelopes(x,z[:,None])
        # Repeated-key contradictions cannot be fixed by any code.
        null.append(dict(seed=seed,offsets=offset,terms=shifted['terms'],coef=shifted['coef'],
                         irreducible=int(((hi-lo).max()+1)//2)))
    write(out,'shifted.json',null)


if __name__=='__main__':
    fit(Path(sys.argv[1]),Path(sys.argv[2]))
