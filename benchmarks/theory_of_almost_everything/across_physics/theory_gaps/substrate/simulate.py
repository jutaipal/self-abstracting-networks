"""Locked reader of a pre-measurement design, paired finite controls."""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from design import Engine, ONE, F, R, T, E, D, search

MODES = ("ordinary", "pool", "relay", "dilation", "idle", "local_priority")
BITS, PRICE, DISTANCE, WINDOW = 5, 6, 9, 6
K, BASE = 80, 20
COST = BITS*PRICE
SEEDS = (872013, 872041)
N = 64


def decode(address, key):
    return address ^ ((key >> (address//2)) & 1)


def transact(key, padding, target, fresh, mapped):
    # Local modules A and A'. Fixed packet width and target calls.
    # A late direct instruction carries private filler instead of a dictionary.
    memory = None if fresh else key
    packet = key if fresh and mapped else padding
    assert 0 <= packet < 2**BITS
    if fresh and mapped:
        memory = packet
    commands = [decode(i, key) if mapped else i for i in target]
    result = [decode(i, memory) if mapped else i for i in commands]
    if mapped:
        # Offline challenge *after* freezing the early record.
        assert all(decode(q, memory) == decode(q, key) for q in range(2*BITS))
    assert result == list(target)
    return COST if fresh and mapped else 0


def world(mode, debit):
    # Forward an ordinary apparatus load by one edge per reference tick.
    # Every mode also has an identical local construction meter.
    channel = [debit]+[0]*DISTANCE
    work, clock, early = 0, 0, None
    demand = 25 if mode == "idle" else K
    stretch = 2 if mode == "dilation" and debit else 1
    for micro in range((DISTANCE+1)*stretch):
        if (micro+1) % stretch:
            continue  # both internal meters wait
        share = debit if clock == 0 and mode in ("pool", "idle") else 0
        extra_wire = debit if clock == 0 and mode == "relay" else 0
        # A shared 110-token pool can instead reserve 60 for this witness
        # and supply the 30-token job out of the rest. Late local traffic
        # consumes the reservation itself.
        if mode == "local_priority":
            available = min(K-BASE, 110-BASE-(debit if clock == 0 else 0))
        else:
            available = K-BASE-share-extra_wire
        served = min(demand, available-channel[-1])
        assert served >= 0
        work += served
        channel = [0]+channel[:-1]
        clock += 1
        if clock == WINDOW:
            early = WINDOW*K-work
    assert clock == DISTANCE+1 and WINDOW < DISTANCE
    return early, clock*K-work-early


def classify(answers, best):
    probe, coefficients, _ = best
    y = int(answers @ coefficients)
    labels = Engine.compatible(("local", "pool"), [probe], [y], radius=0)
    return labels[0] if len(labels) == 1 else "unknown"


def run(folder):
    # Probe choices precede all random draws. No mode or key enters the decoder.
    pair, _ = search([ONE])
    four, _ = search([ONE, F, R])
    for a in range(1 << BITS):
        for b in range(a):
            assert any(decode(i, a) != decode(i, b) for i in range(2*BITS))
    for k, a, w, h in itertools.product(range(10), repeat=4):
        assert (min(w,max(0,k-a-h)) < min(w,max(0,k-a))) == (
            0 < h and a < k and 0 < w and k < w+a+h)
    out = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        counts = {m:Counter() for m in MODES}
        with (folder/f"world-{seed}.csv").open("w", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(["trial","key","padding","target","k","f","r","joint",
                             "errors","mode","early00","early01","early10","early11",
                             "late_difference","pair_clean","pair_offset","four_offset"])
            for t in range(N):
                key, pad = map(int, rng.integers(0,2**BITS,2))
                target = rng.permutation(2*BITS).tolist()
                k, f, r = map(int, rng.integers(-18,19,3))
                joint = int(rng.integers(-D,D+1))
                errors = rng.integers(-E,E+1,4)
                load = [transact(key,pad,target,a,b) for a,b in zip(F,R)]
                assert np.array_equal(load, COST*T)
                records = {}
                for mode in MODES:
                    early, late = np.array([world(mode, u) for u in load]).T
                    assert np.array_equal(late-late[0], (0 if mode == "idle" else COST)*T)
                    clean = early+k+errors+joint*T
                    observed = clean+f*F+r*R
                    records[mode] = observed
                    decisions = (classify(clean,pair), classify(observed,pair),
                                 classify(observed,four))
                    for test, decision in zip(("pair_clean","pair_offset","four_offset"),
                                              decisions):
                        counts[mode][test+"_"+decision] += 1
                    want = "pool" if mode in ("pool","relay") else "local"
                    assert decisions[0] == decisions[2] == want
                    writer.writerow([t,key,pad,"".join(map(str,target)),k,f,r,joint,
                                     " ".join(map(str,errors)),mode,*observed,
                                     late[3]-late[0],*decisions])
                assert np.array_equal(records["pool"],records["relay"])
        out[seed] = counts
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder/"simulation.json").write_text(json.dumps(run(folder), sort_keys=True, indent=1)+"\n")
