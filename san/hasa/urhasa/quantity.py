"""Exact two-factor search for small anonymous alphabets.

Only strings and labels enter learn(). This deliberately narrow hypothesis
class assumes a complete crossing, local unary actions, a small signed
reducer and exact empirical input symmetries. No natural-language parser.
"""
from itertools import combinations, product
from dataclasses import dataclass, field

from .writer import UrHASA
from .discovery import Inconsistent

REDUCE = {
    'sum': sum, 'first': lambda a: a[0], 'last': lambda a: a[-1],
    'min': min, 'max': max,
    'alternating': lambda a: sum(a[::2])-sum(a[1::2]),
}


def _split(seq, left):
    return tuple(i for i in seq if i in left), tuple(i for i in seq if i not in left)


def _rectangle(samples,left):
    u, v, cells = set(), set(), {}
    for x,y in samples:
        a,b = _split(x,left)
        if not a or not b or (a,b) in cells:
            return None
        u.add(a)
        v.add(b)
        if len(u)*len(v)>len(samples):
            return None
        cells[a,b] = y
    if len(u)*len(v)==len(samples) and min(len(u),len(v))>1:
        return {a:{b:cells[a,b] for b in sorted(v)} for a in sorted(u)}
    return None


def _map(pairs,states):
    d = {}
    for x,y in pairs:
        if d.setdefault(x,y)!=y:
            return None
    return d if set(d)==set(d.values())==states else None


def _signed(n):
    return (n>0)-(n<0)


def _reducers(reference,stats):
    alphabet = sorted(set().union(*reference))
    if len(alphabet)>6:
        raise ValueError('reducer search capped at six symbols')
    states = set(reference.values())
    for w in product((-1,0,1),repeat=len(alphabet)):
        if next((v for v in w if v),0)!=1:  # quotient global polarity
            continue
        weights = dict(zip(alphabet,w))
        values = [(tuple(weights[s] for s in b),y) for b,y in reference.items()]
        for name,op in REDUCE.items():
            stats['reductions'] += 1
            decode = {}
            for a,y in values:
                sign = _signed(op(a))
                if decode.setdefault(sign,y)!=y:
                    break
            else:
                if len(decode)==len(states)==3:
                    yield weights,name,decode


def _edit(seq,edit):
    if edit=='reverse':
        return seq[::-1]
    return tuple(edit.get(t,t) for t in seq)


def _edits(reference):
    alphabet = sorted(set().union(*reference))
    tests = {'identity': {},'reverse':'reverse'}
    for i,j in combinations(alphabet,2):
        tests[f'swap_{i}_{j}'] = {i:j,j:i}
    for name,e in tests.items():
        images = {x:_edit(x,e) for x in reference}
        if set(images.values())==set(reference):
            tab = _map(((reference[x],reference[z]) for x,z in images.items()),
                       set(reference.values()))
            if tab is not None:
                yield name,e,tab


def _act(i):
    return f'act_{i}'


@dataclass
class Separation:
    roles: frozenset
    weights: dict
    reducer: str
    decode: dict
    actions: dict
    lookup: dict
    edits: dict
    writer: object
    cache: dict = field(default_factory=dict)

    def program(self,query):
        if query not in self.cache:
            if not query or not set(query)<=self.roles:
                return None
            term = 0
            for token in reversed(query):
                term = (_act(token),term)
            self.cache[query] = self.writer.translate(term).term
        return self.cache[query]

    def score(self,content):
        return REDUCE[self.reducer](tuple(self.weights[t] for t in content))

    def predict(self,x,mode='writer'):
        q,b = _split(x,self.roles)
        if not b or not q or not set(b)<=self.weights.keys():
            return None
        if mode=='writer':
            term = self.program(q)
            if term is None:
                return None
            edits = []
            while term!=0:
                name,term = term
                edits.append(self.edits[name])
            for e in reversed(edits):
                b = _edit(b,e)
            return self.decode[_signed(self.score(b))]
        answer = self.decode[_signed(self.score(b))]
        if mode=='lookup':
            return self.lookup.get(q,{}).get(answer)
        if mode!='direct':
            raise ValueError(mode)
        for token in reversed(q):
            answer = self.actions[token][answer]
        return answer

    def describe(self):
        return dict(operation_tokens=sorted(self.roles), weights=self.weights,
                    reducer=self.reducer, decode=self.decode, actions=self.actions,
                    lookup=[(q,t) for q,t in self.lookup.items()], edits=self.edits,
                    source=self.writer.source_values,target=self.writer.target_values,
                    correspondences=self.writer.correspondences,rules=dict(self.writer.rules))


def _infer(cells,roles,stats,bridge):
    # Classes are equal columns of the observed response matrix. Choose an
    # injective singleton row as coordinates. This fixes an arbitrary gauge.
    profiles = set(zip(*(d.values() for d in cells.values())))
    if len(profiles)!=3:
        return
    ref = next((r for q,r in cells.items() if len(q)==1 and len(set(r.values()))==3),None)
    if ref is None:
        return
    states = set(ref.values())
    lookup = {q:_map(((ref[b],y) for b,y in row.items()),states) for q,row in cells.items()}
    if any(v is None for v in lookup.values()):
        return
    actions = {}
    for t in sorted(roles):
        pairs = ((cells[q[1:]][b] if len(q)>1 else ref[b],y)
                 for q,row in cells.items() if q[0]==t and (len(q)==1 or q[1:] in cells)
                 for b,y in row.items())
        action = _map(pairs,states)
        if action is None:
            return
        actions[t] = action
    for q,table in lookup.items():
        for s,y in table.items():
            for t in reversed(q):
                s = actions[t][s]
            if s!=y:
                return
    stats['action_systems'] += 1
    for weights,reducer,decode in _reducers(ref,stats):
        if not bridge:
            yield Separation(roles,weights,reducer,decode,actions,lookup,{},None)
            continue
        # Independent carrier names. No left/right label pairs given to discovery.
        edits = list(_edits(ref))
        left = [(_act(t),(u,),v) for t,f in actions.items() for u,v in f.items()]
        right = [(name,(f'c{u}',),f'c{v}') for name,e,f in edits for u,v in f.items()]
        if len({tuple(sorted(d.items())) for d in actions.values()}) > len(
                {tuple(sorted(d.items())) for _,_,d in edits}):
            continue
        try:
            w = UrHASA.discover(left,right).forward
        except Inconsistent:
            stats['incompatible_bridges'] += 1
            continue
        if any(rule is None for rule in w.rules.values()):
            continue
        solution = Separation(roles,weights,reducer,decode,actions,lookup,
                              {n:e for n,e,_ in edits},w)
        # Execute translated edits on the actual strings, including every
        # observed compound. A carrier automorphism alone cannot ground output IDs.
        if all(solution.predict(q+b)==y for q,row in cells.items() for b,y in row.items()):
            yield solution


def learn(strings, labels, *, bridge=True):
    """Return a unique factored program or abstain. Inputs use opaque integer IDs."""
    if len(strings)!=len(labels) or not strings:
        raise ValueError("one answer required per input")
    data = sorted((tuple(x),int(y)) for x,y in zip(strings,labels))
    if len({x for x,_ in data})!=len(data):
        raise ValueError("expected distinct inputs")
    alphabet = sorted(set().union(*(set(x) for x,_ in data)))
    if len(alphabet)>10:
        raise ValueError('exponential split search capped at ten symbols')
    stats = dict(oriented_splits=0,rectangles=0,action_systems=0,reductions=0,incompatible_bridges=0)
    candidates = []
    for n in range(1,len(alphabet)):
        for part in combinations(alphabet,n):
            roles = frozenset(part)
            cells = _rectangle(data,roles)
            stats['oriented_splits'] += 1
            if cells is not None:
                stats['rectangles'] += 1
                candidates.extend(_infer(cells,roles,stats,bridge))
    stats['solutions'] = len(candidates)
    stats['alternatives'] = [dict(reducer=c.reducer,weights=c.weights,decode=c.decode)
                             for c in candidates]
    return (candidates[0] if len(candidates)==1 else None),stats
