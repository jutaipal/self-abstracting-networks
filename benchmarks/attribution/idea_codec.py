"""A positive SAN description with a decoder that does not read the ledger or the feature table.

Run as a script to emit the scientific actions reconstructed by native SemanticComposer.
Token order, routing, composition rule and grouping are part of the stream.
The SAN runtime and this codec are the fixed machine for all comparisons.
"""
import hashlib
import json
from math import comb
from pathlib import Path

from san.hasa.urhasa.terms import Language, Op
from san.hasa.urhasa.writer import UrHASA, Writer
from san.visionary.semantic_composer import SemanticComposer, StructuralConcept

CODES = ("subset", "list", "dense", "literal")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def languages():
    a = Language.finite("SC", (0,1), (Op("join", 2, max),))
    b = Language.finite("ring", (0,1), (Op("xor",2,lambda x,y:x^y), Op("and",2,lambda x,y:x*y)))
    return a,b


def learn_merge():
    a,b = languages()
    # Only the forward direction is required. Join alone cannot recover XOR.
    pair = UrHASA.fit(a,b,budget=800,max_ops=4,rounds=2)
    check(not pair.forward.missing, "merge missing")
    return pair.forward.encode()


def num(n, width):
    check(0 <= n < (1 << width), "out of range")
    return format(n, "0%db"%width) if width else ""


def gamma(n):
    check(n>0,"positive gamma")
    return "0"*(n.bit_length()-1)+bin(n)[2:]


def strings(names):
    return gamma(len(names))+"".join(gamma(len(s.encode()))+"".join(num(x,8) for x in s.encode())
                                     for s in names)


def subset(indices, n, codec):
    ids = sorted(indices)
    k = len(ids)
    check(k>0 and len(set(ids))==k and 0<=ids[0]<=ids[-1]<n, "index set")
    if codec == "dense":
        return "".join(str(int(i in indices)) for i in range(n))
    if codec == "list":
        return gamma(k)+"".join(num(i,(n-1).bit_length()) for i in ids)
    check(codec=="subset","code")
    # Combinatorial number system in colexicographic order.
    rank = sum(comb(v,j) for j,v in enumerate(ids,1))
    return gamma(k)+num(rank,(comb(n,k)-1).bit_length())


def price(actions, groups, n, g, codec):
    return len(subset(actions,n,codec))+len(subset(groups,g,codec))


def encode(vocab, names, rule, items, codec, literal):
    n,g = len(vocab),len(names)
    header = num(CODES.index(codec),2)+strings(vocab)+strings(names)+gamma(len(rule))+rule
    if codec=="literal":
        body="".join(subset(a,n,"dense") for a in literal)
    else:
        header+=num(len(items),8)
        body="".join(subset(a,n,codec)+subset(r,g,codec) for a,r in items)
    bits=header+body
    padding=(-len(bits))%8
    raw=int(bits+"0"*padding,2).to_bytes((len(bits)+padding)//8,"big")
    return raw,dict(shared_header_bits=len(header),variable_bits=len(body),padding_bits=padding,
                    model_bits=len(bits),file_bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


class Reader:
    def __init__(self,raw):
        self.bits="".join(num(b,8) for b in raw)
        self.pos=0

    def take(self,n):
        start=self.pos
        self.pos+=n
        check(0<=n and self.pos<=len(self.bits),"truncated stream")
        return self.bits[start:self.pos]

    def get(self,n):
        return int(self.take(n) or "0",2)

    def positive(self):
        n=0
        while self.get(1)==0:
            n+=1
            check(n<=24,"size limit")
        return (1<<n)+self.get(n)

    def names(self):
        return [bytes(self.get(8) for _ in range(self.positive())).decode()
                for _ in range(self.positive())]

    def subset(self,n,code):
        if code=="dense":
            return frozenset(i for i in range(n) if self.get(1))
        k=self.positive()
        check(k<=n,"bad subset length")
        if code=="list":
            ids=[self.get((n-1).bit_length()) for _ in range(k)]
            check(ids==sorted(set(ids)) and ids[-1]<n,"invalid list")
            return frozenset(ids)
        rank=self.get((comb(n,k)-1).bit_length())
        check(rank<comb(n,k),"subset rank")
        ids=[]
        v=n-1
        for j in range(k,0,-1):
            while comb(v,j)>rank:
                v-=1
            ids.append(v)
            rank-=comb(v,j)
            v-=1
        check(rank==0,"rank residue")
        return frozenset(ids)


def read_stream(raw):
    r=Reader(raw)
    code=CODES[r.get(2)]
    vocab,names=r.names(),r.names()
    n,g=len(vocab),len(names)
    check(n==len(set(vocab)) and g==len(set(names)),"duplicate name")
    a,b=languages()
    merge=Writer.decode(r.take(r.positive()),a,b)
    if code=="literal":
        items=[(r.subset(n,"dense"),frozenset([k])) for k in range(g)]
    else:
        items=[(r.subset(n,code),r.subset(g,code)) for _ in range(r.get(8))]
    check(0<=len(r.bits)-r.pos<8 and "1" not in r.bits[r.pos:],"trailing bits")
    return vocab,names,merge,items


def recompose(raw):
    vocab,names,merge,items=read_stream(raw)
    composer=SemanticComposer()
    concepts=[StructuralConcept("B%03d"%j,"science","discrete_atomic","dual_nested",
                    "branched_tree",0.5,0.5,0.5,injectable_motifs=tuple(vocab[i] for i in sorted(actions)))
              for j,(actions,_) in enumerate(items)]
    out={}
    rule=merge.write(("join",0,1))
    for j,g in enumerate(names):
        selected=[concepts[i] for i,(_,routes) in enumerate(items) if j in routes]
        sc=composer.compose(mode="orthogonal_fuse",inject=selected,target_medium="science",
                            context_gate="Retain the supplied scientific operations.")
        # Parse SC's actual structural instructions. The seven aesthetic coordinates
        # are deliberately neutral. No target answers, contributor fields or IDs enter.
        ops=sc.to_dict()["nested_injection_rules"]
        got=[0]*len(vocab)
        for line in ops:
            label,sep,value=line.partition(" structural operator: ")
            check(sep and label.startswith("Inject [B") and value in vocab,"unexpected SC output")
            k=vocab.index(value)
            got[k]=merge.target.evaluate(rule,got[k],1)
        out[g]=[token for bit,token in zip(got,vocab) if bit]
    return out


if __name__=="__main__":
    import sys
    print(json.dumps(recompose(Path(sys.argv[1]).read_bytes()),indent=2))
