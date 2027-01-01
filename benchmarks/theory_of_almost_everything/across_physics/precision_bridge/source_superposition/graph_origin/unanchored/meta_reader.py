"""Executable meta-code. Parent decoder supplies both common prices and numerical semantics."""
from functools import lru_cache
from decoder import Reader,FAMILY,PORTS,OPS,VOC,ARITY,SIZES,width

KINDS = FAMILY+("learned",)
TASKS = ("Q","force","G","C","P2","P4","P6","P8","D")
HOLE = "?"


@lru_cache(None)
def partitions(n):
    # Unique restricted growth order with blocks encoded as membership masks.
    groups = {k:[] for k in range(1,n+1)}
    def extend(blocks,i):
        if i==n:
            groups[len(blocks)].append(blocks)
            return
        for j,b in enumerate(blocks):
            extend(blocks[:j]+(b|(1<<i),)+blocks[j+1:],i+1)
        extend(blocks+(1<<i,),i+1)
    extend((1,),1)
    return groups


def slots(block):
    return tuple(dict.fromkeys("*" if k in SIZES else k
                 for j,k in enumerate(TASKS) if block&(1<<j)))


def holes(t):
    if isinstance(t,str):
        return int(t==HOLE)
    return sum(holes(a) for a in t[1:])


def fill(t,args):
    if t==HOLE:
        return next(args)
    if isinstance(t,str):
        return t
    return (t[0],*(fill(a,args) for a in t[1:]))


class MetaReader(Reader):
    def rule(self,definitions):
        if self.price==0:
            tag = VOC[self.take(5)]
        elif not self.take(1):
            tag = OPS[self.take(3)]
        elif not self.take(1):
            tag = PORTS[self.take(4)]
        else:
            tag = "ref"
        if tag=="ref":
            if definitions is None:
                return HOLE
            t = definitions[self.take(width(len(definitions)))]
            children = [self.rule(definitions) for _ in range(holes(t))]
            return fill(t,iter(children))
        if tag in PORTS:
            return tag
        return (tag,*(self.rule(definitions) for _ in range(ARITY[tag])))

    def read_meta(self):
        self.price = self.take(1)
        n = 8+self.take(1)
        pool = partitions(n)[self.gamma()]
        split = pool[self.take(width(len(pool)))]
        bridge = ([self.translation(),self.translation()],self.take(7))
        masks = {key:[self.take(1) for _ in range(size)] for key,size in SIZES.items()}
        if any(sum(v)*2!=len(v) for v in masks.values()):
            raise ValueError("unbalanced graph mask")
        tasks,library = {},[]
        for b in split:
            self.method = KINDS[self.take(2)]
            layout = slots(b)
            if self.method=="learned":
                defs = [self.rule(None) for _ in range(self.take(1)+1)]
                library.append(defs)
                programs = [self.rule(defs) for _ in layout]
            else:
                programs = self.block(len(layout))
            received = dict(zip(layout,programs))
            for i,k in enumerate(TASKS[:n]):
                if b&(1<<i):
                    tasks[k] = received["*" if k in SIZES else k]
        if self.i!=len(self.s):
            raise ValueError("trailing data")
        return tasks,masks,bridge,library
