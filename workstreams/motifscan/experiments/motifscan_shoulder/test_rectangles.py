import numpy as np
from shoulder import propose_shoulders
words=["AACGTC","CACGTC","AATGTC","CATGTC"];bg=np.array([1000]*4);rng=np.random.default_rng(73)
def stream(e):
    def gen(counts):
        p=np.r_[counts,50000-sum(counts)]/50000
        ns=rng.multinomial(50000,p)
        return [s for s,n in zip(words+["GGGGGG"],ns) for _ in range(n)]
    return gen(bg+e),gen(bg)
for e,expected in [(np.array([5000,3000,3000,1800]),[]),(np.array([5000,3000,3000,2600]),[3])]:
    a,b=stream(e),stream(e);s,c=[np.array([r.count(w) for w in words]) for r in a]
    table=dict(kmer=words,signal=s,background=c,excess=s-c,localmax=[1,0,0,0])
    ids,ev=propose_shoulders(table,[0],a,b);assert ids==expected;print(ids,ev)
