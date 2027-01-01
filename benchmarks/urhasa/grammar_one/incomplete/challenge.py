"""Exhibit alternatives compatible with the entire transcript if coverage is dropped."""
import numpy as np
from fit import save
from sharing.blind import complete,pack
from .checkpoints import read
from .plan import OUT
from .prepare import Replay
from .space import PAIR,ALL,ARR,ORBIT


def challenge():
    history=Replay()
    x=np.array([[history.read(i,j) for j in range(12)] for i in range(22)])
    true,counts=complete(x.reshape(-1,3,4),4)
    assert np.array_equal(true,read('recovered'))
    codes=x@(1<<np.arange(12))
    known=set(PAIR[codes].flatten())
    out={}
    for name,rec in read('severe_input').items():
        for mode in ('off','on'):
            visible=np.array(rec['visible'])
            report=read('acquisition')['severe'][name]['acquisition'][mode]
            for i,j,value,b in report['observations']:
                assert visible[i,j]==-1
                visible[i,j]=b
            assert np.all((visible<0)|(visible==x))
            for i,j in zip(*np.nonzero(visible<0)):
                alt=codes[i]^(1<<j)
                added=set(PAIR[alt])-known
                if not added:
                    continue
                y=x.copy()
                y[i,j]^=1
                other,changed=complete(y.reshape(-1,3,4),4)
                if other!=true:
                    assert np.all((visible<0)|(visible==y))
                    out[name+'_'+mode]=dict(panel=int(i),cell=int(j),true=int(x[i,j]),
                        altered=int(y[i,j]),outside_pairs=sorted(map(int,added)),
                        original=counts,alternative=changed,
                        removed=sorted(set(map(pack,true))-set(map(pack,other))),
                        added=sorted(set(map(pack,other))-set(map(pack,true))))
                    break
    return out


if __name__=='__main__':
    rows=challenge()
    for key,row in rows.items():
        print(key,row['panel'],row['cell'],row['alternative'][-1])
    save(OUT/'challenge.json',rows)
