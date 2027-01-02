"""Check the six declared winner lists at 9629852e using exact rational ties."""
import ast
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from math import log2,prod
from pathlib import Path
import sys

# The initial row is given. Only four out of sixteen labels are ever used.
F,B,P,L = range(4)  # Fourier, boundary, Pauli, local flux
ROWS = ((F,L,P),(B,P,F),(F,P,L),(L,B),(P,B,L),(B,L,F))


def source_rows(path):
    tree = ast.parse(path.read_text())
    fields = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.walk(tree)
              if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
              and n.targets[0].id in ('all_primitives','scales_observed')}
    labels = fields['all_primitives']
    assert len(set(labels))==len(labels)==16
    return tuple(tuple(labels.index(w) for w in row) for _,row in fields['scales_observed'])


def ratio(rows):
    # Probability divided by uniform probability, updated after each batch.
    counts = Counter(rows[0])
    p = Fraction(1)
    for row in rows[1:]:
        assert len(set(row))==len(row)
        denom = 16 + 2*sum(counts.values())
        p *= Fraction(prod(16*(2*counts[j]+1) for j in row),denom**len(row))
        counts.update(row)
    return p


def audit(rows):
    observed = ratio(rows)
    assert round(log2(observed),2)==15.93
    cases = []
    for perm in permutations(range(1,6)):
        r = ratio((rows[0],)+tuple(rows[i] for i in perm))
        cases.append(dict(order=perm,ratio=str(r),gain=log2(r),tail=r>=observed))
    null = Counter()
    totals = Counter(j for row in rows for j in row)
    for proposal in product(*(combinations(range(4),len(row)) for row in rows[1:])):
        new = (rows[0],)+proposal
        if Counter(j for row in new for j in row)==totals:
            null[str(ratio(new))]+=1
    assert set(null)=={str(observed)}
    forward = sum(c['tail'] for c in cases)
    sizes = [len(row) for row in rows]
    matched = [c for c in cases if [len(rows[i]) for i in c['order']]==sizes[1:]]
    assert len(matched)==24 and all(c['ratio']==str(observed) for c in matched)
    # Counterfactual order-blind code. Send active support, allowing any
    # 4-subset among 16, then 2 bits per label. Include subset size in 4
    # bits for 1..16. First row is context in both models. Here the support
    # must contain its three labels, so the remaining identity costs 4 bits.
    # Fixed ordered slots and known row lengths match Gemini's conditioning.
    code_bits = 4 + 4 + 2*sum(sizes[1:])
    return dict(observed_gain=log2(observed),flat_bits=56,prior_bits=56-log2(observed),
                dictionary_bits=code_bits,all_permutations=len(cases),at_least=forward,
                order_p=forward/len(cases),exact_size_matched_ties=len(matched),
                count_matched_assignments=dict(null),permutations=cases)


if __name__=='__main__':
    if len(sys.argv)>2:
        assert source_rows(Path(sys.argv[2]))==ROWS
    out = audit(ROWS)
    print({k:v for k,v in out.items() if k!='permutations'})
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
