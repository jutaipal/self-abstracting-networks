"""Persistent float32 directions and executable trees over adjacent inputs.

A token m represents u + m*v with one swap bit. At level j>1 the two
arguments must be actual expressions retained from the previous level.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np

from .neural_archive import DenseReLU
from .float_primitives import pair_sweep, PENALTIES, relative_error, _nll

TRANSFER_PRICES = (1.,.5,2.,1.)
PENALTY_GRID = (0.,1.e4,1.e5,3.e5,6.e5,1.e6,2.e6,4.e6,8.e6,1.6e7,3.2e7,6.4e7)


def _check(net):
    if net.ternary or any(len(w)%16 for w in net.weights):
        raise ValueError("expected float32 layers, input widths divisible by 16")
    if sum(w.size for w in net.weights)>4000000:
        raise ValueError("network outside pilot limits")


def _split(a,swap):
    return np.where(swap,a[1::2],a[::2]),np.where(swap,a[::2],a[1::2])


def _ratio(a):
    swap = abs(a[1::2])>abs(a[::2])
    u,v = _split(a,swap)
    return np.divide(v,u,out=np.zeros_like(u),where=u!=0),swap


def _append(old,samples,first):
    # Use actual observed float32 coefficients, never invented centroids.
    pool = np.unique(np.asarray(samples,np.float32))
    pool = np.setdiff1d(pool,old)
    if not len(pool):
        if len(old):
            return old.copy()
        raise ValueError("no donor directions")
    if first:
        centers = np.linspace(-np.pi/4,np.pi/4,257)
        centers = (centers[1:]+centers[:-1])/2
        angle = np.arctan(pool.astype(float))
        j = np.searchsorted(angle,centers).clip(0,len(pool)-1)
        k = (j-1).clip(0)
        chosen = np.unique(pool[np.where(abs(angle[k]-centers)<abs(angle[j]-centers),k,j)])
    else:
        # Spend the new slots on observed slopes far from retained neighbours.
        # At most one insertion per gap, chosen close to its angular midpoint.
        a = np.arctan(np.sort(old.astype(float)))
        angle = np.arctan(pool.astype(float))
        gaps = np.searchsorted(a,angle)
        ends = np.r_[-np.pi/4,a,np.pi/4]
        center = (ends[gaps]+ends[gaps+1])/2
        index = np.lexsort((abs(angle-center),gaps))
        ix = index[np.r_[True,np.diff(gaps[index])!=0]]
        dist = np.minimum(angle[ix]-ends[gaps[ix]],ends[gaps[ix]+1]-angle[ix])
        chosen = pool[ix[np.argsort(-dist,kind="stable")[:64]]]
    return np.concatenate((old,chosen))


def _merge(a,n,book):
    """Orthogonal projection on a union of two disjoint child supports."""
    ratio,swap = _ratio(a)
    u,v = _split(a,swap)
    s,t = _split(n,swap)
    order = np.argsort(book,kind="stable")
    m = book[order].astype(float)
    j = np.searchsorted(m,ratio).clip(0,len(m)-1)
    k = (j-1).clip(0)
    def extra(idx):
        return (s*t)*(v-u*m[idx])**2/(s+m[idx]**2*t)
    # Nearest of the two neighbours in the induced metric.
    idx = np.where(extra(k)<=extra(j),k,j)
    norm = s+m[idx]**2*t
    amp = (s*u+t*v*m[idx])/norm
    token = 2*order[idx]+swap
    return amp,norm,token.astype(np.int32),extra(idx)


@dataclass(frozen=True)
class Vocabulary:
    slopes: np.ndarray
    sizes: tuple
    grid: bool = False

    def __post_init__(self):
        a = np.asarray(self.slopes,dtype=np.float32).copy()
        if (a.ndim!=1 or not self.sizes or len(self.sizes)>4 or self.sizes[-1]!=len(a)
                or not 1<=self.sizes[0]<=256 or len(a)>448 or any(
                    not 0<=v-u<=64 for u,v in zip(self.sizes,self.sizes[1:]))
                or not np.all(np.isfinite(a)&(abs(a)<=1))):
            raise ValueError("invalid dictionary")
        if self.grid and (not np.array_equal(a,_grid()) or len(a)!=256):
            raise ValueError("invalid fixed grid")
        a.setflags(write=False)
        object.__setattr__(self,"slopes",a)

    def prefix(self,depth):
        if not 1<=depth<=len(self.sizes):
            raise ValueError("invalid prefix")
        return Vocabulary(self.slopes[:self.sizes[depth-1]],self.sizes[:depth],self.grid)

    def base_only(self):
        n = self.sizes[0]
        return Vocabulary(self.slopes[:n],(n,)*len(self.sizes),self.grid)

    def code(self):
        head = struct.pack("<BB",int(self.grid),len(self.sizes))
        return head+np.asarray(self.sizes,"<u2").tobytes()+(
            b"" if self.grid else self.slopes.astype("<f4").tobytes())


def _grid():
    return np.tan((np.arange(256)+.5-128)*np.pi/512).astype(np.float32)


def fixed_grid():
    return Vocabulary(_grid(),(256,)*4,True)


def learn_vocabulary(donors, *, previous=None):
    """Discover a persistent vocabulary using donor networks only.

    previous optionally supplies actual FPG1 programs for the first cycle.
    Calls fitted in a cycle stay fixed when learning the next one.
    """
    donors = tuple(donors)
    if not donors:
        raise ValueError("no donors")
    for m in donors:
        _check(m)
    if previous is None:
        previous = [pair_sweep(m,prices=(2.,),penalties=(PENALTIES[9],))[0] for m in donors]
    previous = tuple(previous)
    if len(previous)!=len(donors):
        raise ValueError("one program per donor")
    slopes = np.concatenate([l.slope for g in previous for l in g.layers])
    states = [(w.astype(float),np.ones(w.shape)) for m in donors for w in m.weights]
    if not len(slopes):
        # No shared interval found. Expose the donor's raw pair directions.
        slopes = np.concatenate([_ratio(a)[0].ravel() for a,n in states])
    book = np.empty(0,np.float32)
    sizes = []
    for level in range(4):
        if level:
            slopes = np.concatenate([_ratio(a)[0].ravel() for a,n in states])
        book = _append(book,slopes,level==0)
        sizes.append(len(book))
        states = [_merge(a,n,book)[:2] for a,n in states]
    return Vocabulary(book,tuple(sizes))


def _bits(size):
    return int(2*size-1).bit_length()


def _roots(active):
    for level,m in enumerate(active):
        yield m if level+1==len(active) else m & ~active[level+1].repeat(2,axis=0)


def _masks(d,h,tokens):
    active = [np.ones((d,h),bool)]
    for ids in tokens:
        prev = active[-1]
        m = ids>=0
        if m.shape!=(len(prev)//2,h) or np.any(m & ~(prev[::2]&prev[1::2])):
            raise ValueError("missing child")
        active.append(m)
    return active


@dataclass
class TreeLayer:
    width: int
    bias: np.ndarray
    tokens: tuple
    amplitudes: tuple

    def masks(self):
        return _masks(self.width,len(self.bias),self.tokens)

    def expand(self,vocab):
        # Backward expansion is independent of forward common subexpressions.
        masks = self.masks()
        roots = list(_roots(masks))
        coef = np.zeros(masks[-1].shape,float)
        for i in reversed(range(len(roots))):
            coef[roots[i]] = self.amplitudes[i]
            if i:
                ids = self.tokens[i-1]
                slope = vocab.slopes[np.maximum(ids,0)//2]
                flip = ids%2==1
                nxt = np.empty(masks[i-1].shape,float)
                nxt[::2] = np.where(flip,coef*slope,coef)
                nxt[1::2] = np.where(flip,coef,coef*slope)
                coef = nxt
        return coef.astype(np.float32)

    def prepare(self,vocab):
        """Share one arithmetic node per unique bound call in a layer."""
        from scipy.sparse import csr_matrix
        masks = self.masks()
        refs = np.broadcast_to(np.arange(self.width)[:,None],masks[0].shape)
        nodes = []
        rows,cols = [],[]
        cursor = self.width
        for i,mask in enumerate(_roots(masks)):
            rows.append(np.nonzero(mask)[1])
            cols.append(refs[mask])
            if i==len(self.tokens):
                break
            ids = self.tokens[i]
            keep = masks[i+1]
            left,right = _split(refs,ids%2==1)
            items = np.column_stack((left[keep],right[keep],ids[keep]//2))
            distinct,inv = np.unique(items,axis=0,return_inverse=True)
            refs = np.full(ids.shape,-1,int)
            refs[keep] = cursor+inv.reshape(-1)
            cursor += len(distinct)
            nodes.append(distinct)
        op = csr_matrix((np.concatenate(self.amplitudes),
                         (np.concatenate(rows),np.concatenate(cols))),
                        shape=(len(self.bias),cursor))
        def apply(x):
            bank = np.empty((cursor,len(x)),np.float32)
            bank[:self.width] = x.T
            pos = self.width
            for table in nodes:
                i,j,q = table.T
                bank[pos:pos+len(table)] = bank[i]+vocab.slopes[q,None]*bank[j]
                pos += len(table)
            return (op @ bank).T+self.bias
        return apply,[len(n) for n in nodes],int(op.nnz)


@dataclass
class TreeNetwork:
    vocab: Vocabulary
    layers: tuple
    divisor: int

    def expand(self):
        return DenseReLU(tuple(l.expand(self.vocab) for l in self.layers),
                         tuple(l.bias.copy() for l in self.layers),self.divisor)

    def prepare(self):
        plan = [l.prepare(self.vocab) for l in self.layers]
        def predict(X):
            x = np.asarray(X,dtype=np.float32)/np.float32(self.divisor)
            if x.ndim!=2 or x.shape[1]!=self.layers[0].width:
                raise ValueError("input shape")
            for i,(apply,_,_) in enumerate(plan):
                x = apply(x)
                if i+1<len(plan):
                    x = np.maximum(x,0)
            if not np.isfinite(x).all():
                raise ArithmeticError("nonfinite scores")
            return x
        counts = [sum(x) for x in zip(*(p[1] for p in plan))]
        roots = sum(p[2] for p in plan)
        calls = [sum(int(np.sum(l.tokens[j]>=0)) for l in self.layers)
                 for j in range(len(self.vocab.sizes))]
        return predict,dict(calls=calls,unique=counts,roots=roots,
                            multiplies=roots+sum(counts),bytes=len(self.code()),
                            dictionary_bytes=len(self.vocab.code()))

    def logits(self,X):
        return self.prepare()[0](X)

    def code(self):
        parts = [struct.pack("<4sIBH",b"TRP1",self.divisor,len(self.layers),
                             self.layers[0].width),self.vocab.code()]
        for l in self.layers:
            parts.append(struct.pack("<H",len(l.bias)))
            parts.append(l.bias.astype("<f4").tobytes())
            for ids,size in zip(l.tokens,self.vocab.sizes):
                on = ids>=0
                val = ids[on,None]>>np.arange(_bits(size)) & 1
                parts.append(np.packbits(on,bitorder="little").tobytes())
                parts.append(np.packbits(val,bitorder="little").tobytes())
            parts.append(np.concatenate(l.amplitudes).astype("<f4").tobytes())
        return b"".join(parts)


def read_tree(blob):
    """Self-contained decoder. Reject noncanonical flags, indices and lengths."""
    pos = 0
    def take(n):
        nonlocal pos
        if n<0 or pos+n>len(blob):
            raise ValueError("truncated graph")
        pos += n
        return blob[pos-n:pos]
    def floats(n):
        a = np.frombuffer(take(4*n),"<f4").astype(np.float32)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite coefficient")
        return a
    def bits(n):
        a = np.unpackbits(np.frombuffer(take((n+7)//8),"u1"),bitorder="little")
        if np.any(a[n:]):
            raise ValueError("noncanonical padding")
        return a[:n]
    magic,div,count,d = struct.unpack("<4sIBH",take(11))
    grid,depth = struct.unpack("<BB",take(2))
    if (magic!=b"TRP1" or not div or not 1<=count<=32 or grid>1
            or not 1<=depth<=4):
        raise ValueError("invalid header")
    sizes = struct.unpack("<"+"H"*depth,take(2*depth))
    v = Vocabulary(_grid() if grid else floats(sizes[-1]),sizes,bool(grid))
    layers = []
    cap = 4000000
    for _ in range(count):
        h, = struct.unpack("<H",take(2))
        cap -= d*h
        if cap<0 or d%16 or not d or not h:
            raise ValueError("invalid shape")
        bias = floats(h)
        tokens = []
        for level,size in enumerate(sizes,1):
            on = bits((d>>level)*h).reshape(d>>level,h).astype(bool)
            n = int(on.sum())
            width = _bits(size)
            ids = bits(n*width).reshape(n,width) @ (1<<np.arange(width))
            if (ids>=size*2).any():
                raise ValueError("bad token")
            m = np.full(on.shape,-1,np.int32)
            m[on] = ids
            tokens.append(m)
        masks = _masks(d,h,tokens)
        amps = tuple(floats(int(m.sum())) for m in _roots(masks))
        layers.append(TreeLayer(d,bias,tuple(tokens),amps))
        d = h
    if pos!=len(blob):
        raise ValueError("trailing bytes")
    return TreeNetwork(v,tuple(layers),div)


def _keys(tokens):
    # Collision-free, position independent descriptions of balanced subtrees.
    # Each row lists the ordered tokens by breadth from root to leaves.
    d,h = tokens[-1].shape
    fields = [a.reshape(d,-1,h).transpose(0,2,1) for a in reversed(tokens)]
    rows = np.concatenate(fields,axis=2).astype("<i2")
    return np.ascontiguousarray(rows).view("V"+str(2*rows.shape[2])).reshape(d,h)


class FrozenExpressions:
    """Optional strict grammar. Accept only compositions witnessed on donors.

    The search index is unnecessary for inference. The deployed program still
    pays for every token in the expression, even when its body was inherited.
    """
    def __init__(self,donors,vocab):
        self.vocab = vocab
        tables = [[] for _ in vocab.sizes]
        for net in donors:
            session = TransferSession(net,vocab)
            for j,row in enumerate(tables):
                g = session.advance()
                row.extend(_keys(l.tokens).ravel() for l in g.layers)
        if not tables[0]:
            raise ValueError("no donors")
        self.tables = tuple(np.unique(np.concatenate(a)) for a in tables)

    def allows(self,tokens):
        return np.isin(_keys(tokens),self.tables[len(tokens)-1])

    def matches(self,g):
        if self.vocab.prefix(len(g.vocab.sizes)).code()!=g.vocab.code():
            raise ValueError("incompatible dictionaries")
        return [sum(int(np.sum(self.allows(l.tokens[:i+1]) & (l.tokens[i]>=0)))
                    for l in g.layers) for i in range(len(g.vocab.sizes))]


class TransferSession:
    """One reversible trajectory. Later prices cannot rewrite committed children."""

    def __init__(self,net,vocab,*,grammar=None):
        _check(net)
        if grammar is not None and grammar.vocab.code()!=vocab.code():
            raise ValueError("incompatible grammar")
        self.grammar = grammar
        self.vocab = vocab
        self.net = net
        self.energy = sum(np.square(w.astype(float)).sum() for w in net.weights)
        self.energy = float(self.energy/sum(w.size for w in net.weights)) or 1.
        self.stages = [[(w.astype(float),np.ones(w.shape),np.zeros(w.shape,np.int32))
                        for w in net.weights]]

    @property
    def depth(self):
        return len(self.stages)-1

    def advance(self,price=1.,penalty=0.):
        if self.depth>=len(self.vocab.sizes):
            raise ValueError("dictionary exhausted")
        if not (np.isfinite(price) and np.isfinite(penalty) and price>0 and penalty>=0):
            raise ValueError("invalid price or penalty")
        size = self.vocab.sizes[self.depth]
        new = []
        for a,n,previous in self.stages[-1]:
            amp,norm,token,extra = _merge(a,n,self.vocab.slopes[:size])
            ready = (previous[::2]>=0)&(previous[1::2]>=0)
            # Every tested location pays a fixed mask bit. Each accepted
            # merge removes a float amplitude and adds one oriented index.
            eligible = 32*price-_bits(size)>=penalty*(extra/self.energy)
            token[~(ready&eligible)] = -1
            if self.grammar is not None and self.depth:
                body = [history[len(new)][2] for history in self.stages[1:]]+[token]
                token[~self.grammar.allows(body)] = -1
            new.append((amp,norm,token))
        self.stages.append(new)
        return self.current()

    def undo(self):
        if not self.depth:
            raise ValueError("already at original")
        self.stages.pop()
        return self.current()

    def current(self):
        if not self.depth:
            return self.net
        layers = []
        for j,(w,b) in enumerate(zip(self.net.weights,self.net.biases)):
            active = [stage[j][2]>=0 for stage in self.stages]
            amps = tuple(stage[j][0][mask].astype(np.float32)
                         for stage,mask in zip(self.stages,_roots(active)))
            tokens = tuple(stage[j][2].copy() for stage in self.stages[1:])
            layers.append(TreeLayer(len(w),b.copy(),tokens,amps))
        return TreeNetwork(self.vocab.prefix(self.depth),tuple(layers),self.net.divisor)


def transfer_sweep(net,vocab,*,prices=(1.,),penalties=PENALTY_GRID,depth=None,grammar=None):
    """Yield full histories. A new penalty restarts a path, never a price change."""
    prices = tuple(prices)
    if depth is None:
        depth = len(vocab.sizes)
    if not prices or not 1<=depth<=len(vocab.sizes):
        raise ValueError("empty schedule or invalid depth")
    for penalty in penalties:
        s = TransferSession(net,vocab,grammar=grammar)
        yield tuple(s.advance(prices[i%len(prices)],penalty) for i in range(depth))


def select_tree(net,graphs,X,y,*,e=.005,nll_slack=.001):
    """Validation-only selection over complete deployable prefixes with fallback."""
    from .float_primitives import literal_pairs
    y = np.asarray(y)
    ref = net.logits(X)
    if (not np.isfinite(e) or not np.isfinite(nll_slack) or min(e,nll_slack)<0
            or not len(ref) or y.shape!=(len(ref),) or y.dtype.kind not in "iu"
            or y.min()<0 or y.max()>=ref.shape[1] or not np.isfinite(ref).all()):
        raise ValueError("bad tolerances or validation data")
    target = _nll(ref,y)
    base = literal_pairs(net)
    limit = len(base.code())
    trace = []
    for i,g in enumerate(graphs):
        row = dict(index=i,bytes=len(g.code()),error=relative_error(net,g))
        trace.append(row)
    for row in sorted(trace,key=lambda r:(r["bytes"],r["error"],r["index"])):
        if row["bytes"]>=limit or row["error"]>e or e==0:
            continue
        g = graphs[row["index"]]
        z = g.logits(X)
        change = int(np.sum(ref.argmax(1)!=z.argmax(1)))
        delta = _nll(z,y)-target
        row.update(changed=change,delta_nll=delta)
        if change==0 and delta<=nll_slack:
            row["selected"] = True
            return g,trace
    return base,trace
