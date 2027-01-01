"""Select installed languages on training functions only. All costs in bits."""
import contextlib,io,itertools,json,random,sys
with contextlib.redirect_stdout(io.StringIO()):
    from language_controls import banks,cache,parents
names=['iterate','algebra','sets','geometry']
def payload(t):
    b=cache[t]['bits']
    return [min(b['literal'],b.get('local',999))-3]+[
        (b[n]-3 if n!='iterate' or t in parents else 999) for n in names]
def cost(ts,mask,fee):
    ids=[0]+[i+1 for i in range(4) if mask>>i&1]
    # Four-bit manifest. Direct has a one-bit radius selector. Other languages
    # include their own variable-length data. No cross-language calls.
    total=4+fee*mask.bit_count()+len(ts)*(len(ids)-1).bit_length()
    for t in ts:
        bits=payload(t)
        bits[0]+=1
        total+=min(bits[i] for i in ids)
    return total
def orbit(t):
    return min(sum(((t>>(int(f'{x:05b}'[::-1],2) if rev else x))&1)<<x
                   for x in range(32))^c for rev in [0,1] for c in [0,2**32-1])
def name(m):
    return '+'.join(n for i,n in enumerate(names) if m>>i&1) or 'direct'
def run():
    allsets={**banks,'mixed':set().union(*banks.values())}
    for key,ts in allsets.items():
        groups=sorted({orbit(t) for t in ts})
        random.Random(8039).shuffle(groups)
        g=set(groups[:len(groups)//2])
        train=sorted(t for t in set(ts) if orbit(t) in g)
        test=sorted(set(ts)-set(train))
        assert not {orbit(t) for t in train}&{orbit(t) for t in test}
        for fee in (0,64,256,1024,4096):
            a=[cost(train,m,fee) for m in range(16)]
            b=[cost(test,m,fee) for m in range(16)]
            def select(ms):return min(ms,key=lambda m:(a[m],m.bit_count(),m))
            best=select(range(16))
            single=select([0,1,2,4,8])
            print(key,len(train),len(test),fee,name(best),b[best],name(single),b[single],
                  b[0],b[15],min(b),','.join(map(str,a)),','.join(map(str,b)))
if __name__=='__main__': run()
