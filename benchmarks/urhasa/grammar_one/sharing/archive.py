"""Retrospective induction from the three-site projection of one archived bank."""
import json,sys
from itertools import permutations
from .learn import OUT
from .blind import empirical,proj,complete
from fit import save


def induce(triples,binary):
    allowed=sorted(set(triples))
    observed,counts=complete(allowed,4)
    # Remove each entire orbit, independently. No target labels for selection.
    orbits={min(proj(p,ix) for ix in permutations(range(3))) for p in allowed}
    ablations=[]
    for p in sorted(orbits):
        drop={proj(p,ix) for ix in permutations(range(3))}
        _,n=complete([t for t in allowed if t not in drop],4)
        ablations.append(dict(dropped=sorted(drop),remaining=n))
    learned=empirical(observed,binary)
    return dict(observations=allowed,counts=counts,ablations=ablations,panels=observed,learned=learned)


if __name__=='__main__':
    # Discard site 4 and its control, identities, frequencies, seeds and ordering.
    rows=json.loads((OUT/'discovery.json').read_text())['records']['85601']['trials']
    d=induce([proj(t['profiles'],(0,1,2)) for t in rows],sys.argv[1])
    print(len(d['observations']),d['counts'],[a['remaining'][-1] for a in d['ablations']])
    print(d['learned']['proof'])
    save(OUT/'archive.json',d)
