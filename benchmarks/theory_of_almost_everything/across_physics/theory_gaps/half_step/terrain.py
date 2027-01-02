"""Independent exact simulator. No search code or score tables."""
from collections import defaultdict
from fractions import Fraction as Q


def apply_u(a,b):
    # Unnormalised Gaussian integers. Common factors cancel in readout.
    (r,s),(t,v)=a,b
    return ((r-s+t+v,r+s+v-t),(r+s+t-v,s-r+t+v))


def wave_block(word,plus):
    a,b=((1,0),(0,0)) if plus else ((0,0),(1,0))
    for pulse in word:
        if pulse=="U":
            a,b=apply_u(a,b)
        else:
            assert pulse=="V"
            b=(-b[1],b[0])
    left=a[0]**2+a[1]**2
    right=b[0]**2+b[1]**2
    return Q(left,left+right)


def wave(word,plus=True):
    # Propagate a mixture if a middle detector was read and discarded.
    p=Q(int(plus))
    for run in word.split("M"):
        p=p*wave_block(run,True)+(1-p)*wave_block(run,False)
    return p


def hidden(name,word,plus=True):
    # Eight vertices in binary order or a physical four-cycle.
    big=name=="eight"
    size=8 if big else 4
    def flag(i):
        return i%2 if big else int(i>=2)
    mu=[int(flag(i)==plus) for i in range(size)]
    for pulse in word:
        result=[0]*size
        if pulse=="M" and (big or name.startswith("reset")):
            for i in range(size):
                for j in range(size):
                    if flag(i)==flag(j):
                        result[j]+=mu[i]
        else:
            for i in range(size):
                if pulse=="M":
                    j=i
                elif big:
                    x,y,z=i>>2,(i//2)%2,i%2
                    j=(4*x+2*(1-z)+y) if pulse=="U" else (4*(1-y)+2*x+z)
                elif pulse=="U":
                    j=(i+1)%4
                else:
                    assert pulse=="V"
                    j=i^((int(name[-1])>>flag(i))&1)
                result[j]+=mu[i]
        mu=result
    return Q(sum(n for i,n in enumerate(mu) if flag(i)),sum(mu))


def chance(name,word,plus=True):
    return wave(word,plus) if name=="wave" else hidden(name,word,plus)


def adaptive(name,policy):
    probabilities={"":Q(1)}
    while probabilities and len(next(iter(probabilities)))<len(policy):
        after=defaultdict(Q)
        for history,mass in probabilities.items():
            options=policy[len(history)]
            key=int(history or "0",2)%len(options)
            p=chance(name,options[key],not history or history[-1]=="1")
            after[history+"1"]+=mass*p
            after[history+"0"]+=mass*(1-p)
        probabilities=dict(after)
    assert sum(probabilities.values())==1
    return probabilities
