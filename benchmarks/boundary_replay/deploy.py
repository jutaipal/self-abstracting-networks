"""A packed model can be invoked without a training set, scores or auxiliary files."""
import struct
import numpy as np
from .reader import forward, finer, unpack_graph, decode_collection
from .gate import select, uncertain


def execute(packet, x, supplied=None):
    mode, guard, n, q = struct.unpack_from('<BBHH',packet)
    code, rule, graph = packet[6:6+n],packet[6+n:6+n+q],memoryview(packet)[6+n+q:]
    if mode==1 and guard==0 and q>0:
        from san.hasa.part_rule import predict
        if supplied is None:
            nets = decode_collection(bytes(graph))
            i,j = np.indices((8,8))
            mask = ((abs(i-3.5)<2)&(abs(j-3.5)<2)).ravel()
            supplied = np.stack([np.stack([forward(net, x*m)[0] for m in (mask,~mask)],1)
                                 for net in nets])
        else:
            nets = None
        base = predict(rule,supplied)
        flagged = select(code,base)
        out = base.copy()
        if flagged.any():
            if nets is None:
                nets = decode_collection(bytes(graph))
            for i, active in enumerate(flagged):
                if active.any():
                    out[i,active] = forward(nets[i],x[active])[0]
        return out,flagged,base
    if mode!=2 or q!=0 or guard>1:
        raise ValueError("unknown route")
    pairs,p,f = unpack_graph(graph)
    final, masks, fast = [],[],[]
    for net,detail in pairs:
        z,err = forward(net,x,p if guard else 0)
        active = select(code,z)
        if guard:
            active |= uncertain(z,err)
        result = z.copy()
        if active.any():
            full = finer(net,detail,p,f)
            result[active] = forward(full,x[active])[0]
        final.append(result)
        masks.append(active)
        fast.append(z)
    return np.stack(final), np.stack(masks), np.stack(fast)
