"""Exact lossless comparison on unordered, distinct 16-bit snapshots (n = 8)."""
from itertools import permutations
from math import comb
from pathlib import Path
from random import Random
import csv
import json
import sys

import numpy as np

WIDTH, N, SEED = 16, 8, 20270101
U = 1 << WIDTH
RAW = (comb(U, N) - 1).bit_length()
PERMS = np.asarray(list(permutations(range(N))), dtype=np.int32)
FAMILIES = ("symmetric", "boundary", "both_orders")


def start(x, family):
    # 10 + literal, or 11 + short flag 0 + which uniform state.
    # Escape 11 + 1 + literal is dominated by 10. Symmetric reserves 11.
    return 4 if family != "symmetric" and x in (0, U-1) else 18


def encode(path, family):
    direct = list(path)
    backwards = family == "both_orders" and start(path[-1], family) < start(path[0], family)
    if backwards:
        direct.reverse()
    first = direct[0]
    head = "110" + str(int(first != 0)) if start(first, family) == 4 else f"10{first:016b}"
    if family == "both_orders":
        head += str(int(backwards))
    for x,y in zip(direct,direct[1:]):
        d = x ^ y
        head += f"0{d.bit_length()-1:04b}" if d.bit_count()==1 else f"1{y:016b}"
    return head


def raw_code(bag):
    # Combinatorial number system, colexicographic rank of a set.
    rank = sum(comb(x,i) for i,x in enumerate(sorted(bag),1))
    return "0"+format(rank, f"0{RAW}b")


def decode(bits, family):
    cursor = 0
    def read(k):
        nonlocal cursor
        if cursor+k > len(bits):
            raise ValueError("incomplete packet")
        v = int(bits[cursor:cursor+k],2)
        cursor += k
        return v
    if read(1) == 0:
        r = read(RAW)
        if r >= comb(U,N):
            raise ValueError("out-of-range set rank")
        values = []
        top = U
        for i in range(N,0,-1):
            lo,hi = i-1,top
            while lo+1 < hi:
                m = (lo+hi)//2
                if comb(m,i)<=r:
                    lo = m
                else:
                    hi = m
            values.append(lo)
            r -= comb(lo,i)
            top = lo
        result = frozenset(values)
    else:
        special = read(1)
        if special and family == "symmetric":
            raise ValueError("boundary model not available in the symmetric language")
        x = read(WIDTH) if not special or read(1) else read(1)*(U-1)
        flip = family == "both_orders" and read(1)
        values = [x]
        for _ in range(N-1):
            x = read(WIDTH) if read(1) else x ^ (1<<read(4))
            values.append(x)
        result = tuple(reversed(values)) if flip else tuple(values)
    if cursor != len(bits) or len(set(result)) != N:
        raise ValueError("trailing bits or repeated observation")
    return result


def subproblem(bag):
    """Minimum transition bits, count and second distinct cost per pair of ends.
    Independent reference for the vectorised complete permutation search.
    """
    n = len(bag)
    full = (1<<n)-1
    table = {}
    for first in range(n):
        dp = {(1<<first,first): {0:1}}
        for mask in range(1,full):
            if not (mask>>first & 1):
                continue
            for last in range(n):
                costs = dp.get((mask,last))
                if not costs:
                    continue
                top = sorted(costs.items())[:2]
                remaining = full ^ mask
                while remaining:
                    one = remaining & -remaining
                    nxt = one.bit_length()-1
                    remaining -= one
                    charge = 5 if (bag[last]^bag[nxt]).bit_count()==1 else 17
                    dst = dp.setdefault((mask|one,nxt),{})
                    for cost,count in top:
                        dst[cost+charge] = dst.get(cost+charge,0) + count
        for last in range(n):
            if first != last:
                table[first,last] = sorted(dp[full,last].items())[:2]
    return table


def dp_scores(bag, family, table):
    costs = {}
    for (first,last),group in table.items():
        header = start(bag[first],family)
        if family=="both_orders":
            header = 1+min(header,start(bag[last],family))
        for payload,count in group:
            c = header + payload
            costs[c] = costs.get(c,0) + count
    return sorted(costs.items())[:2]


def search(records, truth=None, check_dp=False):
    # Sorting normalises storage only. Scores use every permutation. Truth is
    # consulted after fitting, solely to score recovery.
    bag = sorted(map(int,records))
    if len(bag)!=N or len(set(bag))!=N or min(bag)<0 or max(bag)>=U:
        raise ValueError("expected eight distinct 16-bit values")
    delta = np.bitwise_xor.outer(bag, bag)
    edge = np.where((delta & (delta-1))==0,5,17)
    payload = edge[PERMS[:,:-1],PERMS[:,1:]].sum(axis=1)
    lookup = subproblem(bag) if check_dp else None
    raw = raw_code(bag)
    assert decode(raw,"boundary")==frozenset(bag)
    results = {}
    for family in FAMILIES:
        initial = np.array([start(x,family) for x in bag])
        header = initial[PERMS[:,0]]
        if family=="both_orders":
            header = 1+np.minimum(header,initial[PERMS[:,-1]])
        costs = header + payload
        bins = np.bincount(costs)
        best = [(int(i),int(bins[i])) for i in np.flatnonzero(bins)[:2]]
        if lookup is not None:
            assert best==dp_scores(bag,family,lookup)
        bits,count = best[0]
        chosen = np.flatnonzero(costs==bits)
        # Lexicographic witness only. Never select it to resolve an ambiguity.
        witness = tuple(bag[i] for i in PERMS[chosen[0]])
        pkt = encode(witness,family)
        assert decode(pkt,family)==witness and len(pkt)==bits
        reverse = encode(witness[::-1],family)
        assert decode(reverse,family)==witness[::-1]
        if family!="boundary":
            assert len(reverse)==bits and count%2==0
        wins = bits<len(raw)
        status = ("no_gain" if not wins else "unique" if count==1 else
                  "reversal_pair" if count==2 and len(reverse)==bits else "multiple")
        alternative = bits if count>1 else min(len(raw),best[1][0] if len(best)>1 else len(raw))
        rec = dict(status=status,raw=len(raw),best_path=bits,best_paths=count,
            next_distinct=best[1][0] if len(best)>1 else "",reverse_bits=len(reverse),
            total=min(len(raw),bits),arrow_margin=max(0,alternative-bits),
            packet=pkt if wins else raw)
        if truth is not None:
            true_score = len(encode(truth,family))
            opposite = len(encode(truth[::-1],family))
            rec.update(true_bits=true_score,opposite_bits=opposite,
                       truth_optimal=int(wins and true_score==bits),
                       identified_correct=int(status=="unique" and true_score==bits),
                       identified_wrong=int(status=="unique" and true_score!=bits))
        results[family] = rec
    return results


def trials():
    for k in range(32):
        seed = SEED+k
        rng = Random(seed)
        flips = rng.sample(range(WIDTH),N-1)
        for kind,initial in (("uniform",0),("ordinary",0x5555)):
            xs = [initial]
            for i in flips:
                xs.append(xs[-1] ^ (1<<i))
            # Each ordinary origin still has both values outside the seven flips.
            assert not set(xs[1:]) & {0,U-1} or initial==0
            yield seed,kind,xs
            if kind=="uniform":
                yield seed,"opposite_truth",xs[::-1]
                yield seed,"complement",[v^(U-1) for v in xs]
                order = rng.sample(range(WIDTH),WIDTH)
                yield seed,"coordinates",[sum(((v>>i)&1)<<j for j,i in enumerate(order)) for v in xs]
        yield seed,"cycle",[x^(x>>1) for x in range(N)]
        yield seed,"uniform_null",rng.sample(range(U),N)


def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    raw = []
    reference = {}
    for seed,kind,truth in trials():
        shuffled = truth.copy()
        Random(seed+1000003).shuffle(shuffled)
        checks = search(shuffled,check_dp=(seed<SEED+2))
        scored = search(shuffled[::-1],truth)
        for family,data in scored.items():
            assert all(data[k]==v for k,v in checks[family].items())
            signature = (data['total'],data['best_paths'],data['status'],data['arrow_margin'])
            if kind=='uniform':
                reference[seed,family] = signature
            if kind in ('coordinates','opposite_truth','complement'):
                assert signature==reference[seed,family]
            raw.append(dict(seed=seed,kind=kind,language=family,
                bag=' '.join(map(str,shuffled)),truth=' '.join(map(str,truth)),**data))
    with (dest/'scores.tsv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=raw[0],delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(raw)
    summary = {}
    for kind in sorted(set(r['kind'] for r in raw)):
        summary[kind]={}
        for family in FAMILIES:
            sub=[r for r in raw if r['kind']==kind and r['language']==family]
            summary[kind][family] = dict(n=len(sub),
                **{v:sum(r['status']==v for r in sub) for v in
                   ['no_gain','unique','reversal_pair','multiple']},
                **{v:sum(r[v] for r in sub) for v in ['identified_correct','identified_wrong','truth_optimal']},
                **{v:sorted(set(r[v] for r in sub)) for v in
                   ['total','best_paths','arrow_margin','best_path','raw','reverse_bits']})
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(len(raw),'scores,',len(raw)//3,'input cases,',14*3,'DP comparisons')

if __name__=='__main__':
    run(Path(sys.argv[1]))
