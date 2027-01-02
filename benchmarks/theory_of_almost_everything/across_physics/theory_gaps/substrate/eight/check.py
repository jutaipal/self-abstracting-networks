"""Small, lossless comparisons. No packages, fitted parameters or test downloads."""
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
from random import Random
import json
import sys

SEED=872401


def bits(x,n):
    assert 0<=x<2**n
    return format(x,'0%db'%n) if n else ''


def fields(p,mode):
    tag=bin(p)[2:]
    return '0'*(len(tag)-1)+tag+bits(mode,3)


def minority(x):
    base='1' if 2*x.count('1')>len(x) else '0'
    return base,[i for i,t in enumerate(x) if t!=base]


def shape(p,d,header):
    if header=='short_first':
        return '1'*(d-1)+'0'
    if header=='long_first':
        return '1'*(p-d)+'0'
    assert header=='equal'
    return bits(d-1,(p-1).bit_length())


def encode(x,d,header):
    p=len(x).bit_length()-1
    q=2**d
    msg=[fields(p,4),shape(p,d,header)]
    count=0
    for j in range(0,len(x),q):
        base,loc=minority(x[j:j+q])
        msg.append(base)
        msg.extend('1'+bits(i,d) for i in loc)
        msg.append('0')
        count+=len(loc)
    return ''.join(msg),count


def controls(x):
    p=len(x).bit_length()-1
    yield 'literal',fields(p,0)+x
    period=next(k for k in range(p+1) if x==x[:2**k]*(2**(p-k)))
    yield 'periodic',fields(p,1)+bits(period,p.bit_length())+x[:2**period]
    base,loc=minority(x)
    yield 'sparse',fields(p,2)+base+''.join('1'+bits(i,p) for i in loc)+'0'
    # Encode the complete subset by its position in colexicographic order.
    rank=sum(comb(v,i+1) for i,v in enumerate(loc))
    size=(comb(len(x),len(loc))-1).bit_length()
    yield 'subset',fields(p,3)+base+bits(len(loc),p+1)+bits(rank,size)


def decode(msg,header='short_first'):
    pos=0
    def take(k):
        nonlocal pos
        pos+=k
        assert pos<=len(msg)
        return msg[pos-k:pos]
    def get(k):
        return int(take(k) or '0',2)
    zeros=msg.index('1')
    take(zeros)
    p=get(zeros+1)
    mode=get(3)
    n=2**p
    if mode==0:
        x=take(n)
    elif mode==1:
        width=2**get(p.bit_length())
        x=take(width)*(n//width)
    elif mode==3:
        base=get(1)
        m=get(p+1)
        rank=get((comb(n,m)-1).bit_length())
        values=[str(base)]*n
        j=n-1
        for i in range(m,0,-1):
            while comb(j,i)>rank:
                j-=1
            values[j]=str(1-base)
            rank-=comb(j,i)
            j-=1
        assert rank==0
        x=''.join(values)
    else:
        if mode==2:
            d=p
        else:
            assert mode==4
            if header=='equal':
                d=get((p-1).bit_length())+1
            else:
                ones=0
                while get(1):
                    ones+=1
                d=ones+1 if header=='short_first' else p-ones
        out=[]
        for _ in range(n//(2**d)):
            base=get(1)
            block=[str(base)]*(2**d)
            while get(1):
                block[get(d)]=str(1-base)
            out+=block
        x=''.join(out)
    assert pos==len(msg)
    return x


def compare(x,header):
    p=len(x).bit_length()-1
    sizes=[]
    counts=[]
    for d in range(1,p+1):
        msg,e=encode(x,d,header)
        assert decode(msg,header)==x
        assert len(msg)==len(fields(p,4))+len(shape(p,d,header))+2*(len(x)>>d)+(d+1)*e
        sizes.append(len(msg))
        counts.append(e)
    if header=='short_first' and len(set(counts))==1 and p>3:
        b=len(x)//8
        assert (sizes[2]<min(sizes[:2]+sizes[3:]))==(b<counts[0]+1<2*b)
    return dict(bits=sizes,exceptions=counts,
                winning_children=[2**(i+1) for i,v in enumerate(sizes) if v==min(sizes)])


def measure(x):
    raw={}
    for name,msg in controls(x):
        assert decode(msg)==x
        raw[name]=len(msg)
    return dict(input=x,alternatives=raw,**{h:compare(x,h)
                 for h in ('short_first','equal','long_first')})


def run():
    rng=Random(SEED)
    cases={}
    for e in (8,16,32,40,48,64):
        a=['0']*256
        for j in rng.sample(range(0,256,2),e):
            a[j]='1'
        cases['paired_'+str(e)]=measure(''.join(a))
        # Post hoc control. Flip the second half at the same boundary in
        # every case. Both global polarities now matter, with no rank hint.
        cases['two_regions_'+str(e)]=measure(''.join(a[:128])+''.join('1' if z=='0' else '0' for z in a[128:]))
        rng.shuffle(a)
        cases['shuffled_'+str(e)]=measure(''.join(a))
    cases['constant']=measure('0'*256)
    cases['periodic']=measure('0011'*64)
    cases['noise']=measure(''.join(str(rng.randrange(2)) for _ in range(256)))
    counts=Counter()
    best=Counter()
    for letters in product('01',repeat=16):
        x=''.join(letters)
        score=compare(x,'short_first')
        key=','.join(map(str,score['winning_children']))
        counts[key]+=1
        controls_min=min(len(v) for _,v in controls(x))
        if min(score['bits'])<controls_min:
            best[key]+=1
    assert sum(counts.values())==65536
    return dict(seed=SEED,records=cases,all_16_site_winners=dict(counts),
                all_16_site_beating_every_control=dict(best))


if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),sort_keys=True,indent=2)+'\n')
