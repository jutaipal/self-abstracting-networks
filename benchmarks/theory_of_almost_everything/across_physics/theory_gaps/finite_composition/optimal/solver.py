"""Finite code and design search. No terrain import and no held-out answers."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine
from catalogue import DIALECTS

# Row order is observed 12-bit record, then *hypothetical* four hidden bits.
# Each instrument occupies three adjacent low-to-high bits of the record.
RECORDS = np.arange(4096)
POS = np.arange(4)
HIDDEN = np.arange(16)
ROWS = ((RECORDS[:, None, None] >> (3*POS)) & 7) + 8*((HIDDEN[:, None] >> POS) & 1)
CODES = json.loads(Path("programs.json").read_text())
VARIANTS = (*DIALECTS, "pool", "separate")
LIMIT = 255  # a mask value, never interpreted as an optimum


def signatures(rows):
    """Algebraic signatures for candidate programs, before any experiment."""
    a,b,c,d = ((rows >> i) & 1 for i in range(4))
    return ((a[...,0]+d[...,0] != b[...,0]+c[...,0]).astype(int)
            + 2*((a[...,1] > b[...,1]) | (c[...,1] > d[...,1]))
            + 4*((a[...,2] != b[...,2]) | (c[...,2] != d[...,2]))
            + 8*((a[...,3]+b[...,3]+c[...,3]+d[...,3]) % 2))


def wire(name, row, share=True):
    bits = format(DIALECTS.index(name), "02b")
    seen = []
    for a in row:
        if share and seen:
            bits += format(seen.index(a), "02b") if a in seen else "11"
        if not share or a not in seen:
            bits += CODES[name]["wires"][a]
        seen.append(a)
    return bits


def deploy(packet, share=True):
    """Parse the actual prefix code, independently evaluating gates on bit masks."""
    pos = 0
    def field(n):
        nonlocal pos
        s = packet[pos:pos+n]
        if len(s) != n:
            raise ValueError("short packet")
        pos += n
        return int(s, 2)

    name = DIALECTS[field(2)]
    def tree():
        if not field(1):
            return (10 if field(1) else 12), 0
        a, x = tree()
        b, y = tree()
        return 15 ^ (a & b if name == "nand" else a | b), x+y+1

    parsed = []
    for j in range(4):
        tag = field(2) if share and j else 3
        if tag == 3:
            parsed.append((field(4), 1) if name == "flat" else tree())
        else:
            parsed.append(parsed[tag])
    if pos != len(packet):
        raise ValueError("trailing bits")
    return name, tuple(a for a,_ in parsed), 8+sum(w for _,w in parsed)


def catalogue_costs():
    fresh = np.ones(ROWS.shape, dtype=bool)
    for j in range(1,4):
        fresh[...,j] = np.all(ROWS[...,:j] != ROWS[...,j:j+1], axis=-1)
    results = {}
    for name, data in CODES.items():
        body = np.array(list(map(len, data["wires"])))[ROWS]
        work = 8 + np.array(data["work"])[ROWS].sum(-1)
        results[name] = (8+(body*fresh).sum(-1), 2+body.sum(-1), work)
    return results


def prices(costs, variant, B):
    options = DIALECTS if variant in ("pool","separate") else (variant,)
    prices = []
    for name in options:
        shared, separate, work = costs[name]
        length = separate if variant=="separate" else shared
        assert length.max() < LIMIT
        prices.append(np.where(work<=B,length,LIMIT))
    # Collapse translations only when they predict the same full table.
    return np.minimum.reduce(prices)


def neighbourhood(records, e):
    masks = [sum(1<<j for j in subset) for k in range(e+1)
             for subset in combinations(range(12),k)]
    return records[:,None] ^ np.array(masks)


def solve(length, records, e):
    """Vectorized exhaustive enumeration. Return all ties, plus all feasible labels."""
    keys = neighbourhood(records,e)
    costs = length[keys].reshape(len(records),-1)
    labels = signatures(ROWS)[keys].reshape(len(records),-1)
    possible = costs < LIMIT
    least = costs.min(1)
    winners = possible & (costs == least[:,None])
    def support(mask):
        return np.bitwise_or.reduce(np.where(mask,1<<labels,0),axis=1)
    return np.stack((possible.sum(1), winners.sum(1), np.where(least==LIMIT,-1,least),
                     support(possible),support(winners)), axis=1)


def per_bit(support):
    """+1 forced present, -1 forced absent, 0 tie or infeasible. Check count first."""
    masks = np.array([sum(1<<i for i in range(16) if i & (1<<j)) for j in POS])
    yes = (support[...,None] & masks) != 0
    no = (support[...,None] & (65535 ^ masks)) != 0
    return yes.astype(int) - no.astype(int)


def design(record):
    """One new reading per unresolved property, over ALL feasible worlds at B32 e0.
    Probe words choose the instrument, first input and second input."""
    candidates = ROWS[record]
    labels = signatures(candidates)
    def append(value, depth):
        return lambda z: z+(value,) if len(z)==depth else None
    actions = {(d,i):append(i,d) for d,n in enumerate((4,2,2)) for i in range(n)}
    def read(z):
        if len(z) != 3:
            return None
        j,x,y = z
        out = 2+12*((candidates[:,j] >> (2*x+y)) & 1)
        if j == 0:
            out += x+y
        if j == 1:
            out = 16-out
        return out,out
    probes = Engine.probes((),actions,{"counts":read},depth=3)
    selected = {}
    for j in POS:
        binary = (labels >> j) & 1
        if binary.min()==binary.max():
            continue
        best = Engine.design(binary, probes, radius=5, max_readings=1)
        assert best.indices and best.gap==12
        p = probes[best.indices[0]]
        assert not Engine.design(binary, probes, radius=6, max_readings=1).indices
        selected[int(j)] = (tuple(i for d,i in p.word), p)
    return selected
