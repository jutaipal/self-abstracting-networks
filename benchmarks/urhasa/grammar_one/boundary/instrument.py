"""Independent physical replay. Test cases never enter design."""
from itertools import combinations
import numpy as np
from fit import save
from intervene.device import ground
from intervene.discover import reader
from .calibrate import pulse
from .identify import read,OUT


def cases(n):
    legal=sorted(ground())
    pair=[(x,x) for x in legal]
    return np.array(pair+[(x,y) for x in legal for y in legal if (x^y).bit_count()==n])


def measure(seed,record):
    abc=np.array(record['abc'])
    fit=record['fit']
    rng=np.random.default_rng([int(seed),88155])
    blocked=rng.integers(3,size=(16,4))
    codes=[]
    raw=[]
    for x,(g,v) in sorted(ground().items()):
        values=[]
        for m in range(16):
            buttons=[j for j in range(4) if m>>j&1]
            outputs=[pulse(abc,fit['tests']['u'+str(i)],g,v,buttons,int(blocked[m,i]))
                     for i in range(4)]
            values.append(outputs)
        codes.append(x)
        raw.append(values)
    return np.array(codes),np.array(raw,np.int64),blocked


def decode(record,raw):
    sensor=reader(record['fit'])
    return np.array([[[sensor(5*i,v) for i,v in enumerate(values)] for values in row]
                     for row in raw],np.int8)


def pack(bits):
    index=[0,1,2,4,8]
    return bits[:,index,:].transpose(0,2,1).reshape(-1,20).astype(int)@(1<<np.arange(20))


def replay(codes,x,y,limit):
    # Old scalar runs use the observed response law. New simultaneous commands
    # can either escape it or continue to act on the apparent wiring.
    i=np.searchsorted(codes,x)
    j=np.searchsorted(codes,y)
    return np.where(np.array([m.bit_count()<=limit for m in range(16)]),j[:,None],i[:,None])


def run():
    data=dict(challenges=cases(2),stress=cases(4))
    for s,r in read('fits').items():
        if s=='88101':
            continue
        codes,values,fallback=measure(s,r)
        bits=decode(r,values)
        np.testing.assert_array_equal(pack(bits),codes)
        data['codes']=codes
        data[s+'_raw']=values
        data[s+'_fallback']=fallback
        print(s,'ordinary',len(codes),'trials',values.size)
    np.savez_compressed(OUT/'integers.npz',**data)


if __name__=='__main__':
    run()
