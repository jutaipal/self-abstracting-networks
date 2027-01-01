"""Exploratory. Find reusable languages for positions inside programs, across all tasks."""
import json
from math import comb
from pathlib import Path
from context_reader import CONTEXTS,SYMBOLS,ContextReader
from decoder import width,SIZES
from meta_reader import TASKS,partitions,slots
from codecs_physics import gamma,binary
from meta import fixed,roots
from evidence import recover
from instrument import candidates
from simulate import OUT,save


def stream(parent,t):
    if isinstance(t,str):
        yield parent,t
    else:
        yield parent,t[0]
        for arg in t[1:]:
            yield from stream(t[0],arg)


def compress(events,common,n):
    blocks = {}
    for b in range(1,1<<len(CONTEXTS)):
        group = tuple(c for i,c in enumerate(CONTEXTS) if b&(1<<i))
        hits = [token for parent,token in events if parent in group]
        words = [s for s in SYMBOLS if s in hits]
        size = len(words)
        assert size>0
        rank = sum(comb(SYMBOLS.index(s),j) for j,s in enumerate(words,1))
        header = binary(size-1,width(len(SYMBOLS)))+binary(rank,width(comb(len(SYMBOLS),size)))
        blocks[b] = group,words,header,len(header)+len(hits)*width(size)
    for k,pool in partitions(len(CONTEXTS)).items():
        ix,split = min(enumerate(pool),key=lambda p:sum(blocks[b][-1] for b in p[1]))
        bits = str(n-8)+gamma(k)+binary(ix,width(len(pool)))+common
        names,domains = [],{}
        for b in split:
            group,words,header,_ = blocks[b]
            names.append(",".join(group))
            bits += header
            domains.update({p:words for p in group})
        overhead = len(bits)
        for p,t in events:
            words = domains[p]
            bits += binary(words.index(t),width(len(words)))
        yield k,"|".join(names),bits,overhead


def main():
    common = fixed(json.loads(Path("../out/invariants.json").read_text())["75101"])
    results = []
    for transcript in json.loads((OUT/"blind.json").read_text()):
        world, = recover(transcript)
        law = candidates()[world]
        tree = roots(law)
        # All nine parent contexts occur in the expanded suite.
        n = 9
        events = [ev for key in slots((1<<n)-1) for ev in stream("root",tree[key])]
        for k,split,bits,head in compress(events,common,n):
            decoded,_,_,_ = ContextReader(bits).read_context()
            assert decoded=={k:tree["*" if k in SIZES else k] for k in TASKS}
            results.append(dict(world=world,scale=law[0],harmonic=law[1],groups=k,
                contexts=split,model_bits=len(bits),header_and_maps_and_lexicons=head,
                token_bits=len(bits)-head,bits=bits,transcript=transcript))
    save("dialects.tsv",results)
    print("Context winners decoded",len(results))


if __name__=="__main__":
    main()
