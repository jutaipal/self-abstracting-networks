"""Exploratory control. Can the observer predict the missing role from sizes?"""
import numpy as np
from codec import audit, spectral, save
from lines import panels, OLD, FRESH, E, learn


def main():
    assert __debug__
    train,t = panels(OLD)
    x,y = panels(FRESH)
    # The inputs arrive without identities. Supplying the unordered
    # record as a canonical triple favors this baseline (no sort cost).
    signs,scores = learn(np.sort(train,axis=1),t)
    assert signs.count(-1)==1
    neg = signs.index(-1)
    z = np.sort(x,axis=1)
    p = spectral(z,np.full(len(z),neg),True)
    header = "10"+"".join("1" if k<0 else "0" for k in signs)
    results = {}
    for e in E:
        prices = audit(z,y,e,{"sorted":(header,p)},True)
        candidates = z.sum(axis=1)[:,None]-2*z
        # Number of possible outputs at this input separated by > 2e.
        # Greedy packing is exact for sorted scalars.
        counts = []
        for line in candidates:
            chosen = []
            for v in sorted(line):
                if not chosen or v>chosen[-1]+2*e:
                    chosen.append(v)
            counts.append(len(chosen))
        import math
        result = dict(costs=prices,packing=counts,
                      worst_case_fixed_bits=(math.prod(counts)-1).bit_length(),
                      hits_without_corrections=int(np.sum(abs(p-y)<=e)))
        results[e]=result
        print(e,prices["sorted"][0],result["worst_case_fixed_bits"])
    save("unlabelled.json",dict(training=scores,signs=signs,results=results))


if __name__=="__main__":
    main()
