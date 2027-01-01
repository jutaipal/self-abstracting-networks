"""Shuffle tokens of the same arity across fixed trees. A syntactic control only."""
from math import comb
import csv
import numpy as np
from context_reader import SYMBOLS,CONTEXTS,ContextReader
from decoder import OPS,ARITY,SIZES,width
from meta_reader import partitions
from codecs_physics import gamma
from dialects import stream
from simulate import OUT,save


def measure(events,seed,draws=999):
    words = np.array([SYMBOLS.index(symbol) for _,symbol in events])
    arity = np.array([ARITY.get(token,0) for token in SYMBOLS])[words]
    stack,parents = [],[]
    for i,(parent,symbol) in enumerate(events):
        j = stack.pop() if stack else -1
        assert parent==("root" if j<0 else events[j][1])
        parents.append(j)
        stack.extend([i]*arity[i])
    assert not stack
    rng = np.random.default_rng(seed)
    tokens = np.tile(words,(draws+1,1))
    for k in range(3):
        use = arity==k
        tokens[1:,use] = rng.permuted(tokens[1:,use],axis=1)
    # The parent name follows the shuffled operator, not the original one.
    context = np.array([CONTEXTS.index(t) if t in OPS else 0 for t in SYMBOLS])
    groups = context[tokens[:,parents]]
    groups[:,np.array(parents)<0] = 0
    m = len(CONTEXTS)
    ids = np.arange(len(tokens))[:,None]
    counts = np.zeros((len(tokens),m),int)
    alph = np.zeros_like(counts)
    np.add.at(counts,(ids,groups),1)
    np.bitwise_or.at(alph,(ids,groups),1<<tokens)
    # Cost of every subset is enough to compare all partitions.
    masks = np.arange(1,1<<m)
    used = np.zeros((len(tokens),len(masks)+1),int)
    for i in range(m):
        use = np.flatnonzero(masks&(1<<i))+1
        used[:,use] |= alph[:,i,None]
    byte_counts = np.array([x.bit_count() for x in range(256)])
    size = sum(byte_counts[(used>>k)&255] for k in (0,8,16))
    sizes = np.arange(len(SYMBOLS)+1)
    w = np.array([width(int(max(1,s))) for s in sizes])[size]
    lex = np.array([width(len(SYMBOLS))+width(comb(len(SYMBOLS),s)) for s in sizes])[size]
    body = w*(counts@((np.arange(1<<m)[None,:]>>np.arange(m)[:,None])&1))
    def best(price):
        answer = []
        # Exhaustive for the two-way question, correcting for split selection.
        for k in (1,2):
            pool = partitions(m)[k]
            add = 1+len(gamma(k))+width(len(pool))+49
            answer.append(add+price[:,np.array(pool)].sum(axis=2).min(axis=1))
        return answer
    one,two = best(lex+body)
    flat_one,flat_two = best(24+body)
    return [dict(draw=j,one=int(a),two=int(b),net=int(a-b),bitmap1=int(c),bitmap2=int(d),
                 shuffled="".join(chr(65+i) for i in t))
            for j,(a,b,c,d,t) in enumerate(zip(one,two,flat_one,flat_two,tokens))]


def main():
    with open(OUT/"dialects.tsv") as f:
        table = list(csv.DictReader(f,delimiter="\t"))
    raw,summary = [],[]
    for world in range(4):
        entries = [x for x in table if int(x["world"])==world]
        terms,_,_,_ = ContextReader(entries[0]["bits"]).read_context()
        events = [ev for k,t in terms.items() if k not in SIZES or k=="P2" for ev in stream("root",t)]
        seed = 75501+world
        runs = measure(events,seed)
        r = runs[0]
        assert [r["one"],r["two"]]==[int(a["model_bits"]) for a in entries[:2]]
        raw.extend(dict(world=world,seed=seed,**a) for a in runs)
        values = np.array([x["net"] for x in runs[1:]])
        p = (1+sum(values>=r["net"]))/len(runs)
        summary.append(dict(world=world,seed=seed,gain=r["net"],null_mean=values.mean(),
            null_max=values.max(),p=p,bonferroni_4=min(1,4*p),bitmap1=r["bitmap1"],bitmap2=r["bitmap2"]))
    save("context_shuffles.tsv",raw)
    save("context_null.tsv",summary)


if __name__=="__main__":
    main()
