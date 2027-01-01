"""A sublanguage can change between nodes of a single expression."""
from math import comb
from decoder import PORTS, OPS, SIZES, ARITY, Reader, width
from meta_reader import TASKS, partitions, slots

CONTEXTS = ("root",)+OPS
SYMBOLS = PORTS+OPS


def unrank(rank, count):
    """Combinadic order over subsets of the public token inventory."""
    n = len(SYMBOLS)
    if not 0<count<=n or not 0<=rank<comb(n,count):
        raise ValueError("bad token subset")
    got = []
    for i in range(count,0,-1):
        n -= 1
        while comb(n,i)>rank:
            n -= 1
        rank -= comb(n,i)
        got.append(SYMBOLS[n])
    return tuple(reversed(got))


class ContextReader(Reader):
    def read_context(self):
        n = 8+self.take(1)
        pool = partitions(len(CONTEXTS))[self.gamma()]
        split = pool[self.take(width(len(pool)))]
        bridge = ([self.translation(),self.translation()],self.take(7))
        masks = {key:[self.take(1) for _ in range(size)] for key,size in SIZES.items()}
        if any(sum(v)*2!=len(v) for v in masks.values()):
            raise ValueError("unbalanced graph mask")
        vocab = {}
        for b in split:
            count = self.take(width(len(SYMBOLS)))+1
            rank = self.take(width(comb(len(SYMBOLS),count)))
            words = unrank(rank,count)
            for i,parent in enumerate(CONTEXTS):
                if b&(1<<i):
                    vocab[parent] = words
        def walk(parent):
            words = vocab[parent]
            token = words[self.take(width(len(words)))]
            if token in PORTS:
                return token
            return (token,*(walk(token) for _ in range(ARITY[token])))
        terms = {key:walk("root") for key in slots((1<<n)-1)}
        if self.i!=len(self.s):
            raise ValueError("trailing data")
        return {k:terms["*" if k in masks else k] for k in TASKS[:n]},masks,bridge,vocab
