"""Induce local string transformations and translate opaque query actions.

No scorer, numeric conversion, order on answer values or arithmetic operator
library. The prior is an exact crossing, observable word states, stationary
finite-state scans and symmetry of input relabellings. See the protocol.
"""
from dataclasses import dataclass
from itertools import product, permutations
from functools import lru_cache

from .writer import UrHASA
from .discovery import Inconsistent


class Unsupported(ValueError):
    """A required exact structure is absent from the observations."""


def functional(rows):
    d = {}
    for x,y in rows:
        if d.setdefault(x,y)!=y:
            raise Unsupported("inconsistent transition")
    return d


def view(x,rev):
    return x[::-1] if rev else x


@dataclass
class Rewrite:
    reverse: bool
    steps: dict
    end: dict

    def __call__(self,x):
        q = 0
        out = []
        for t in view(x,self.reverse):
            q,c = self.steps[q,t]
            out.append(c)
        return view(tuple(out)+self.end[q],self.reverse)

    def spec(self):
        return dict(reverse=self.reverse,steps=list(sorted(self.steps.items())),
                    end=list(sorted(self.end.items())))


@lru_cache(maxsize=512)
def rewrites(pairs,max_states=3,probe=False):
    """Exhaust all complete synchronous transducers through the first viable size.

    Read a glyph, emit a glyph, and emit an arbitrary suffix at the end.
    Only retain machines for which every cell and final string is observed.
    Probe mode permits one unobserved cell for selecting the next experiment.
    State numbers are canonical in order of first visit. Orientation is latent.
    """
    alphabet = sorted({t for x,y in pairs for t in x+y})
    if not pairs or any(len(y)<len(x) for x,y in pairs):
        return ()
    if len(alphabet)>3:
        raise Unsupported("alphabet budget")
    for n in range(1,max_states+1):
        cells = list(product(range(n),alphabet))
        found = []
        for rev in (False,True):
            samples = [(view(a,rev),view(b,rev)) for a,b in pairs]
            for targets in product(range(n),repeat=len(cells)):
                trans = dict(zip(cells,targets))
                steps,end = {},{}
                opened = 1
                for x,y in samples:
                    q = 0
                    for t,c in zip(x,y):
                        r = trans[q,t]
                        if r>opened or steps.setdefault((q,t),(r,c))!=(r,c):
                            break
                        if r==opened:
                            opened += 1
                        q = r
                    else:
                        if end.setdefault(q,y[len(x):])==y[len(x):]:
                            continue
                    break
                else:
                    if len(steps)==len(cells) and len(end)==n:
                        found.append(Rewrite(rev,steps,end))
                    elif probe and len(end)==n and len(steps)==len(cells)-1:
                        gap, = set(cells)-set(steps)
                        for c in alphabet:
                            found.append(Rewrite(rev,{**steps,gap:(trans[gap],c)},end))
        if found:
            return tuple(found)
    return ()


def align(words,pad,left,reverse):
    n = max(map(len,words))
    parts = []
    for w in words:
        extra = (pad,)*(n-len(w))
        parts.append(view(extra+w if left else w+extra,reverse))
    return tuple(zip(*parts))


@dataclass
class Readout:
    pad: int
    left: bool
    reverse: bool
    initial: tuple
    steps: dict

    def __call__(self,words):
        q = self.initial
        for column in align(words,self.pad,self.left,self.reverse):
            q = self.steps[q,column]
        return q

    def spec(self):
        return dict(pad=self.pad,left=self.left,reverse=self.reverse,
                    initial=self.initial,steps=list(sorted(self.steps.items())))


def readouts(samples):
    """The minimum possible number of states is the observed answer diversity.

    Test whether this lower bound is attained. Exhaust padding and direction.
    A one-column example constrains a transition from the initial state.
    Longer examples branch only on unobserved internal states.
    """
    targets = sorted(set(samples.values()))
    alphabet = sorted({c for w in samples for a in w for c in a})
    arity = len(next(iter(samples)))
    needed = len(targets)*len(alphabet)**arity
    if needed>48:
        raise Unsupported("readout table budget")
    for pad,left,rev in product(alphabet,(False,True),(False,True)):
        data = sorted([(align(w,pad,left,rev),y) for w,y in samples.items()],
                      key=lambda row:len(row[0]))
        def fill(i,j,q,table):
            if i==len(data):
                if len(table)==needed:
                    yield Readout(pad,left,rev,initial,table.copy())
                return
            x,y = data[i]
            k = q,x[j]
            last = j+1==len(x)
            unknown = k not in table
            values = (y,) if last else targets
            for v in (values if unknown else (table[k],)):
                if last and v!=y:
                    continue
                table[k] = v
                if last:
                    yield from fill(i+1,0,initial,table)
                else:
                    yield from fill(i,j+1,v,table)
                if unknown:
                    del table[k]
        for initial in targets:
            yield from fill(0,0,initial,{})


def rectangle(pairs):
    """Infer a prefix alphabet. Require the empty suffix for every query."""
    first = {x[0] for x,y in pairs}
    other = sorted({t for x,y in pairs for t in x}-first)
    if len(other)>10:
        raise Unsupported("partition budget")
    fits = []
    for bits in product((False,True),repeat=len(other)):
        roles = first|{t for t,b in zip(other,bits) if b}
        cells = {}
        for x,y in pairs:
            i = 0
            while i<len(x) and x[i] in roles:
                i += 1
            if any(t in roles for t in x[i:]):
                break
            cells.setdefault(x[:i],{})[x[i:]] = y
        else:
            suffixes = set(next(iter(cells.values())))
            if (len(suffixes)>1 and () in suffixes and
                    all(set(t)==suffixes for t in cells.values())):
                fits.append((roles,cells))
    if len(fits)!=1:
        raise Unsupported("ambiguous or missing crossing")
    return fits[0]


def relabel(word,edit):
    return tuple(edit[k] for k in word)


def opname(t):
    return f'op_{t}'


def bridge(cells,payload):
    """Construct both empirical languages from observations, with no paired names."""
    q0 = next((q for q in cells if len(q)==1 and
               len(set(cells[q].values()))==len(set(zip(*(v.values() for v in cells.values()))))),None)
    if q0 is None:
        raise Unsupported("no reference chart")
    ref = cells[q0]
    states = set(ref.values())
    tokens = sorted({i for q in cells for i in q})
    actions = {}
    for t in tokens:
        f = functional(((ref[b] if len(q)==1 else cells[q[1:]][b]),y)
                       for q,row in cells.items() if q[0]==t and (len(q)==1 or q[1:] in cells)
                       for b,y in row.items())
        if set(f)!=states:
            raise Unsupported("action grounding")
        actions[t] = f
    edits,tables = {},{}
    for values in permutations(payload):
        edit = dict(zip(payload,values))
        images = {x:relabel(x,edit) for x in ref}
        if set(images.values())!=set(ref):
            continue
        try:
            table = functional((ref[x],ref[z]) for x,z in images.items())
        except Unsupported:
            continue
        name = f'edit_{len(edits)}'
        edits[name],tables[name] = edit,table
    l = [(opname(t),(u,),v) for t,d in actions.items() for u,v in d.items()]
    r = [(name,('r'+repr(u),),'r'+repr(v)) for name,d in tables.items() for u,v in d.items()]
    w = UrHASA.discover(l,r).forward
    return ref,actions,edits,w


def consensus(xs):
    values = set(xs)
    return next(iter(values)) if len(values)==1 else None


@dataclass
class Induced:
    roles: set
    initial: dict
    observed: dict
    rules: dict
    outputs: list
    actions: dict
    edits: dict
    writer: object

    def describe(self):
        return dict(roles=sorted(self.roles),initial=list(self.initial.items()),
                    observed=[(k,sorted(d.items())) for k,d in self.observed.items()],
                    rewrites=[(k,[r.spec() for r in v]) for k,v in self.rules.items()],
                    readouts=[m.spec() for m in self.outputs],
                    actions=[(k,sorted(v.items())) for k,v in self.actions.items()],
                    edits=self.edits,translations=dict(self.writer.rules),
                    correspondences=self.writer.correspondences)

    def channel(self,k,word,lookup):
        s = self.initial[k]
        for t in word:
            s = (self.observed[k,t].get(s) if lookup else
                 consensus(f(s) for f in self.rules[k,t]))
            if s is None:
                return None
        return s

    def predict(self,x,mode='writer'):
        if mode not in ('writer','lookup','direct'):
            raise ValueError(mode)
        i = 0
        while i<len(x) and x[i] in self.roles:
            i += 1
        if not i:
            return None
        key = x[i-1] if x[i-1] in self.initial else None
        ops = x[:i-1] if key is not None else x[:i]
        word = x[i:]
        if not set(ops)<=self.actions.keys() or any((next(iter(self.initial)),t) not in self.rules for t in word):
            return None
        if mode=='direct' and key is not None and ops:
            return None
        if mode!='direct':
            term = 0
            for token in reversed(ops):
                term = (opname(token),term)
            translated = self.writer.translate(term).term
            if translated is None:
                return None
            edits = []
            while translated!=0:
                name,translated = translated
                edits.append(self.edits[name])
            for edit in reversed(edits):
                word = relabel(word,edit)
        if key is not None:
            return self.channel(key,word,mode=='lookup')
        values = tuple(self.channel(k,word,mode=='lookup') for k in self.initial)
        if None in values:
            return None
        y = consensus(f(values) for f in self.outputs)
        if mode=='direct' and y is not None:
            for token in reversed(ops):
                y = self.actions[token][y]
        return y


def induce(pairs):
    """Fit exact string pairs. Return (program or None, diagnostic)."""
    data = sorted(pairs)
    if not data or any(not x or not y for x,y in data) or len(dict(data))!=len(data):
        raise ValueError("expected distinct nonempty inputs and nonempty answer words")
    try:
        roles,cells = rectangle(data)
        registers = {q[0]:d for q,d in cells.items() if len(q)==1 and
                     len({len(y) for y in d.values()})>1}
        if not registers:
            raise Unsupported("no variable-length observable channel")
        others = {q:d for q,d in cells.items() if not (len(q)==1 and q[0] in registers)}
        if not others:
            raise Unsupported("no categorical observations")
        payload = sorted({t for x,y in data for t in x}-roles)
        initial,observed,rules = {},{},{}
        for k,d in registers.items():
            initial[k] = d[()]
            for t in payload:
                table = functional((v,d[x+(t,)]) for x,v in d.items() if x+(t,) in d)
                observed[k,t] = table
                options = rewrites(tuple(sorted(table.items())))
                if not options:
                    raise Unsupported("no complete bounded rewrite")
                rules[k,t] = options
        ref,actions,edits,w = bridge(others,payload)
        samples = functional((tuple(d[b] for d in registers.values()),y) for b,y in ref.items())
        outputs = list(readouts(samples))
        if not outputs:
            raise Unsupported("no minimal complete readout")
        model = Induced(roles,initial,observed,rules,outputs,actions,edits,w)
        if any(model.predict(x)!=y for x,y in data):
            raise Unsupported("failed end-to-end training replay")
        return model,'ok'
    except (Unsupported,Inconsistent) as exc:
        return None,str(exc)


def suggest(pairs,limit=16):
    """Minimax within a finite family of repeated-token queries for each unresolved chart."""
    roles,cells = rectangle(sorted(pairs))
    proposals = []
    for q,d in cells.items():
        if len(q)!=1 or len({len(y) for y in d.values()})==1:
            continue
        for t in sorted({u for x in d for u in x}):
            f = functional((v,d[x+(t,)]) for x,v in d.items() if x+(t,) in d)
            table = tuple(sorted(f.items()))
            if rewrites(table):
                continue
            machines = rewrites(table,probe=True)
            if not machines:
                continue
            predictions = [d[()]]*len(machines)
            catalog = []
            for n in range(1,limit+1):
                predictions = [m(s) for m,s in zip(machines,predictions)]
                if (t,)*n not in d:
                    groups = sorted([predictions.count(v) for v in set(predictions)],reverse=True)
                    catalog.append((groups[0],n,groups))
            if catalog:
                worst,n,groups = min(catalog)
                if worst<len(machines):
                    proposals.append(dict(query=q,token=t,n=n,candidates=len(machines),
                                          worst=worst,partitions=catalog))
    return proposals
