"""Choose a single paired experiment from inferred readouts. No numerical decoder."""
from collections import Counter
from itertools import permutations

from san.hasa.urhasa.induction import relabel


def propose(m,train,limit=20):
    # Use a non-trivial witnessed edit, and score outcome partitions under
    # the same chart. The unknown true state never enters the choice.
    e, = [d for d in m.edits.values() if any(k!=v for k,v in d.items())]
    alphabet = sorted(k for k,v in e.items() if k!=v)
    known = {tuple(t for t in x if t not in m.roles) for x,y in train}
    def answers(w):
        chart = tuple(m.channel(k,w,False) for k in m.initial)
        return [read(chart) for read in m.outputs]
    candidates = []
    for u,v in permutations(alphabet):
        for i in range(1,limit+1):
            for j in range(1,limit+1):
                w = (u,)*i+(v,)*j
                other = relabel(w,e)
                if w in known or other in known or w>other:
                    continue
                groups = sorted(Counter(zip(answers(w),answers(other))).values(),reverse=True)
                candidates.append((groups[0],len(w),w,other,groups))
    best = min(candidates)
    matched = min(x for x in candidates if x[0]==len(m.outputs) and x[1]==best[1])
    return dict(selected=best,matched=matched,candidates=len(candidates))
