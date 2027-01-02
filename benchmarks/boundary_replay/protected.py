"""Standalone calibrated refinement. Accepts only image rows and a paid packet."""
import struct
import numpy as np
from .reader import forward, finer, unpack_graph
from .gate import select


def run(packet,x):
    threshold,n = struct.unpack_from('<dB',packet)
    if not np.isfinite(threshold) or threshold<0:
        raise ValueError("bad contrast budget")
    rule = packet[9:9+n]
    pairs,p,f = unpack_graph(memoryview(packet)[9+n:])
    scores,flags,used = [],[],0
    for net,detail in pairs:
        z,_ = forward(net,x)
        ordered = np.sort(z.astype(float),axis=1)
        flag = ordered[:,-1]-ordered[:,-2] <= threshold
        if n:
            flag |= select(rule,z)
        if flag.any():
            used += len(detail)
            fine = finer(net,detail,p,f)
            z[flag] = forward(fine,x[flag])[0]
        scores.append(z)
        flags.append(flag)
    return np.stack(scores),np.stack(flags),used
