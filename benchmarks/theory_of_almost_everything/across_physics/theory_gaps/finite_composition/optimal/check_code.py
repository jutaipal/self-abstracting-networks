"""Check packet semantics and cost separately from the evaluation script."""
import numpy as np
from solver import CODES, DIALECTS, ROWS, wire, deploy, catalogue_costs


def check():
    costs = catalogue_costs()
    for name in DIALECTS:
        wires = CODES[name]["wires"]
        assert len(set(wires))==16
        assert all(not x.startswith(y) for x in wires for y in wires if x!=y)
        shared, separate, work = costs[name]
        # Every sharing pattern, repeated or fresh, including the all-different case.
        for idx in np.ndindex(ROWS.shape[:2]):
            row = tuple(map(int, ROWS[idx]))
            for flag, lengths in ((True,shared),(False,separate)):
                packet = wire(name,row,flag)
                assert len(packet)==lengths[idx]
                assert deploy(packet,flag)==(name,row,work[idx])
        print(name, "work range", work.min(), work.max(), "shared price", shared.min(), shared.max())
    print(ROWS.shape[0]*ROWS.shape[1]*6, "round trips")


if __name__=="__main__":
    assert __debug__
    check()
