"""Emit fully framed streams for all strategies. Read and verify each record separately."""
import ctypes as c
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
from panels import clean, panels

SEED=20270101
C=c.CDLL(str(Path('archive.so').resolve())).code
C.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_int,c.c_void_p]
C.restype=c.c_int
HEADER=struct.Struct('<BII')
IDX=struct.Struct('<H')
REF=(3,4,5,6)
NON=(0,1,2,7)
CORE=('insect','plant','yeast','ENm001','ENm002')

def encode(s,prior,j,mode):
    ref=mode in REF
    p=prior[j] if ref else b''
    n=len(s)
    assert 0<n<100_000_000 and (not ref or 0<=j<len(prior)<65536)
    buf=c.create_string_buffer(2*n+16)
    stats=(c.c_int*4)()
    nb=C(s,n,p,len(p),mode,buf,len(buf),0,stats)
    assert 0<nb<=len(buf)
    return HEADER.pack(mode,n,nb)+(IDX.pack(j) if ref else b'')+buf[:nb],list(stats)

def decode(msg,prior):
    mode,n,nb=HEADER.unpack_from(msg)
    assert mode<8 and 0<n<100_000_000
    off=HEADER.size
    p=b''
    if mode in REF:
        j,=IDX.unpack_from(msg,off)
        off+=IDX.size
        p=prior[j]
    assert len(msg)==off+nb
    s=c.create_string_buffer(n)
    C(s,n,p,len(p),mode,msg[off:],nb,1,None)
    return s.raw

def unit():
    rng=np.random.default_rng(SEED)
    for n in [1,2,3,4,6,7,8,9,16,99,605,4095,4096,16384,500001]:
        p=rng.integers(0,4,n,dtype=np.uint8).tobytes()
        for s in [p,b'\x03'*n,p[1:]+p[:1],rng.integers(0,4,n,dtype=np.uint8).tobytes()]:
            for m in range(8):
                msg,_=encode(s,[p],0,m)
                assert decode(msg,[p])==s,(m,n)
    print('480 edge-case round trips passed',flush=True)

def measure(name,group,items,condition,rng,records,stream):
    prior=[]
    for i,(label,raw,j) in enumerate(items):
        s=clean(raw)
        if condition=='shuffle':
            s=rng.permutation(np.frombuffer(s,dtype='u1')).tobytes()
        elif condition.startswith('rewire') and i>=2:
            # Uniform earlier tip except the original neighbour. Keep record order.
            alt=int(rng.integers(i-1))
            j=alt+int(alt>=j)
        sizes=[None]*8
        diag=None
        offset=stream.tell()
        for m in range(8):
            if j<0 and m in REF: continue
            msg,st=encode(s,prior,j,m)
            if m==3: diag=st
            # Check every menu member, including rejected proposals.
            assert decode(msg,prior)==s,(name,i,m)
            sizes[m]=len(msg)
            stream.write(msg)
        records.write(json.dumps(dict(panel=name,group=group,condition=condition,i=i,label=label,
            parent=j,original=len(raw),n=len(s),digest=hashlib.sha256(s).hexdigest(),
            offset=offset,sizes=sizes,stats=diag))+'\n')
        prior.append(s)
    print(name,condition,len(prior),sum(map(len,prior)),flush=True)
    records.flush()
    stream.flush()

def run():
    unit()
    rng=np.random.default_rng(SEED)
    with open('info.jsonl','w') as f,open('packets.bin','wb') as b:
        for name,group,items in panels():
            measure(name,group,items,'observed',rng,f,b)
            if name in CORE:
                measure(name,group,items,'shuffle',rng,f,b)
                measure(name,group,items,'rewire0',rng,f,b)
            if name=='insect':
                # Additional decoys keep identical first 512 records and their ancestry.
                for rep in range(1,20):
                    measure('block',group,items[:512],f'rewire{rep}',rng,f,b)

if __name__=='__main__':
    run()
