"""Post hoc compression of four binary follow-ups. Exact rational intervals."""
from fractions import Fraction as F
import hashlib
import math
import numpy as np
from scipy.special import betaln
from longitudinal import subjects,table,OUT,holm

MODES=("raw","pool","arm","base","prev","prev_arm","self","self_nobase")
SEED=777102
N=1999


def code(y,arm,mode=None,bits=None):
    # Baseline, trial assignment, subject boundaries and four visits are given.
    # Decoding has no access to the follow-ups.
    enc=bits is None
    if enc:
        prefix=format(MODES.index(mode),"03b")
    else:
        mode=MODES[int(bits[:3],2)]
        rest=bits[3:]
        start=F(int(rest or "0",2),1<<len(rest))
        stop=start+F(1,1<<len(rest))
    lo,hi=F(0),F(1)
    counts={}
    data=[]
    for i,(baseline,a) in enumerate(zip(y[:,0],arm,strict=True)):
        prev=int(baseline)
        obs=[]
        for t in range(4):
            group={"raw":0,"pool":0,"arm":int(a),"base":int(baseline),
                "prev":prev,"prev_arm":(prev,int(a)),"self":i,"self_nobase":i}[mode]
            if group not in counts:
                counts[group]=[1,1]
                if mode=="self":counts[group][prev]+=2
            z,o=counts[group]
            cut=lo+(hi-lo)*F(z,z+o)
            bit=int(y[i,t+1]) if enc else int(start>=cut)
            if bit:lo=cut
            else:hi=cut
            if not enc:assert lo<=start<stop<=hi
            obs.append(bit)
            if mode!="raw":counts[group][bit]+=2
            prev=bit
        data.append(obs)
    if not enc:return np.array(data)
    # Shortest dyadic interval inside this final arithmetic interval.
    width=hi-lo
    ideal=math.log2(width.denominator)-math.log2(width.numerator)
    n=max(0,math.floor(ideal)-1)
    while True:
        ix=math.ceil(lo*(1<<n))
        if ix+1<=hi*(1<<n):break
        n+=1
    assert ideal-1.e-9<=n<=math.ceil(ideal)+1
    return prefix+format(ix,"0%db"%n),ideal


def length(v):
    # Order-independent beta(1/2,1/2) mixture for sequences grouped by last axis.
    ones=v.sum(-1)
    return (betaln(.5,.5)-betaln(ones+.5,v.shape[-1]-ones+.5))/np.log(2)


def conditional(v):
    return (length(v)-length(v[:,:,:1])).sum(1)


def run():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    result=[]
    tests=[]
    null={}
    for center,(y,arm) in subjects().items():
        block=y[None]
        for m in MODES:
            packet,ideal=code(y,arm,m)
            got=code(y[:,:1],arm,bits=packet)
            np.testing.assert_array_equal(got,y[:,1:])
            if m=="self":np.testing.assert_allclose(ideal,conditional(block)[0])
            if m=="pool":np.testing.assert_allclose(ideal,length(y[:,1:].ravel()))
            if m=="self_nobase":np.testing.assert_allclose(ideal,length(y[:,1:]).sum())
            result.append(dict(test=center,method=m,ideal=ideal,selector=3,bits=len(packet),
                sha256_bitstring=hashlib.sha256(packet.encode()).hexdigest()))
        # Preserve complete follow-up trajectories. Randomly reassign only the
        # baseline status within a given clinic and arm. This tests identity
        # linkage above any benefit from the four follow-ups clustering.
        v=np.broadcast_to(y,(N+1,*y.shape)).copy()
        for a in (0,1):
            ix=np.flatnonzero(arm==a)
            order=rng.random((N,len(ix))).argsort(1)
            v[1:,ix,0]=y[ix,0][order]
            assert (v[:,ix,0].sum(1)==y[ix,0].sum()).all()
        np.testing.assert_array_equal(v[:,:,1:],np.broadcast_to(y[:,1:],v[:,:,1:].shape))
        savings=length(y[:,1:]).sum()-conditional(v)
        # The personal code by itself contains no information about temporal order.
        np.testing.assert_allclose(conditional(v[:1]),conditional(v[:1,:,[0,4,3,2,1]]))
        p=(1+np.count_nonzero(savings[1:]>=savings[0]-1.e-10))/(N+1)
        null["clinic_"+str(center)]=savings
        tests.append(dict(test=center,seed=SEED,N=N,saved_vs_no_baseline=savings[0],
                          null_median=np.median(savings[1:]),p=p))
    for row,p in zip(tests,holm(np.array([z["p"] for z in tests])),strict=True):
        row["holm"]=p
    table("self.tsv",result)
    table("linkage.tsv",tests)
    table("linkage_null.tsv",[dict(rep=i,**{k:float(v[i]) for k,v in null.items()}) for i in range(N+1)])


if __name__=="__main__":run()
