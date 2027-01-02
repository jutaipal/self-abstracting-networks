"""Common, conditional prefix-code interpreter. No target at decode time."""
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

OUT = Path("results")
GAIN = [-2,-1,1,2]  # half units


def save(name, x):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")


def programs(outputs):
    # Expose each primitive as a state transition. Use urH-ASA to
    # enumerate distinct predictions on training inputs, never test.
    actions = {i:(lambda state,i=i:i) for i in outputs}
    def sensor(i):
        if i is not None:
            return outputs[i],outputs[i]
    return [p.word[0] for p in Engine.probes(None,actions,{"read":sensor},depth=1)]


def spectral(x,neg,graph):
    # x has three columns. Either a signed path or F(two inputs) - H(other).
    out = np.zeros(len(x),dtype=np.int64)
    if graph:
        for i in range(3):
            out += np.where(neg==i,-x[:,i],x[:,i])
    else:
        j = np.arange(len(x))
        out = (x[j,(neg+1)%3]+x[j,(neg+2)%3])-x[j,neg]
    return out


def clock(x,d,g,graph):
    # x includes a 49 sample margin at each end. d in quarter ticks.
    lag,a = divmod(d,4)
    j = 49+lag
    left = x[j:j+len(x)-98]
    if a==0:
        return left*g//2
    right = x[j+1:j+len(x)-97]
    raw = (4-a)*left+a*right if graph else 4*left+a*(right-left)
    return (raw*g)//8


def fixed(v,width):
    assert 0<=v<2**width
    return format(v,f"0{width}b")


def gamma(z):
    v = 2*z+1 if z>=0 else -2*z
    b = bin(v)[2:]
    return "0"*(len(b)-1)+b


def encode(y,p,e,head):
    return head+"".join(gamma(int(v)) for v in (y-p+e)//(2*e+1))


def decode(x,n,e,stream,line,graph):
    at = 0
    def get(k):
        nonlocal at
        at += k
        assert at<=len(stream)
        return int(stream[at-k:at],2)
    mode = get(2)
    width = 40 if line else 16
    if mode==0:
        out = np.array([get(width) for _ in range(n)],dtype=np.int64)
        out[out>=2**(width-1)] -= 2**width
        op,registers = 1,2
    else:
        if mode==1:
            pred = np.zeros(n,dtype=np.int64)
            op,registers = 4,4
        elif line:
            if mode==2:
                # Three-bit signed-expression program, exactly one minus.
                signs = [get(1) for _ in range(3)]
                assert sum(signs)==1
                idx = np.full(n,signs.index(1))
            else:
                idx = np.array([get(2) for _ in range(n)])
                assert np.all(idx<3)
            pred = spectral(x,idx,graph)
            op,registers = (9 if mode==2 else 10),7
        else:
            g = GAIN[get(2)]
            d = (get(7)-48)*4 if mode==2 else get(9)-192
            assert -192<=d<=192
            pred = clock(x,d,g,graph)
            op,registers = (7,6) if d%4==0 else (11,9)
        residual = []
        for _ in range(n):
            k = 0
            while get(1)==0:
                k += 1
            v = (1<<k)+(get(k) if k else 0)
            residual.append(v//2 if v%2 else -(v//2))
        out = pred + (2*e+1)*np.array(residual,dtype=np.int64)
    assert at==len(stream)
    return out,at+n*op,64*registers


def audit(x,y,e,candidates,line):
    n = len(y)
    width = 40 if line else 16
    assert max(abs(y))<2**(width-1)
    literal = "00"+"".join(fixed(int(v)%(1<<width),width) for v in y)
    streams = dict(literal=literal,zero=encode(y,0,e,"01"))
    for name,(head,p) in candidates.items():
        streams[name] = encode(y,p,e,head)
    rows = {}
    for name,s in streams.items():
        a,t,m = decode(x,n,e,s,line,True)
        b,t2,m2 = decode(x,n,e,s,line,False)
        assert (t,m)==(t2,m2) and np.array_equal(a,b)
        assert int(np.max(np.abs(a-y)))<=e
        rows[name] = [len(s),t,m,int(max(abs(a-y)))]
    return rows


def best(rows,allowed,n,budgets):
    return [min(([l,name] for name,(l,t,m,err) in rows.items()
                 if name in allowed and t<=n*budget and m<=1024),default=None)
            for budget in budgets]


def mi(x,y):
    # Empirical binary Shannon information in bits.
    counts = np.bincount(2*np.asarray(x,dtype=int)+np.asarray(y,dtype=int),
                         minlength=4).reshape(2,2)
    p = counts/counts.sum()
    prod = p.sum(axis=0)[None,:]*p.sum(axis=1)[:,None]
    nz = p>0
    return float(np.sum(p[nz]*np.log2(p[nz]/prod[nz])))
