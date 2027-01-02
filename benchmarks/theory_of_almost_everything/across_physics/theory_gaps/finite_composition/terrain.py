"""Finite apparatus models. No imports from the experiment search."""
import numpy as np


def apparatus(kind, enabled, s, rng):
    """Return actual successes per setting and a distinct explanation when enabled.

    Each unpadded block has 32*s elementary outcomes, enumerated exactly.
    The alternative mechanisms below have different internal records but
    the observer sees the same totals.
    """
    n=32*s
    if kind=="S":
        # Three disjoint pools: unconditional, left only, right only.
        # A fourth pool responds to the joint opening. No amplitudes needed.
        d,l,r=rng.integers(0,8*s+1,3)
        tickets=np.arange(n)
        results=[]
        twin=[]
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            seen=tickets<d
            if a:
                seen |= (tickets>=8*s)&(tickets<8*s+l)
            if b:
                seen |= (tickets>=16*s)&(tickets<16*s+r)
            ordinary=int(seen.sum())
            # A second sensor can add a coincidence bonus after the two
            # counters have already been combined.
            if enabled:
                seen |= (tickets>=24*s)&(a+b==2)
            results.append(int(seen.sum()))
            twin.append(ordinary+8*s*a*b)
    elif kind=="T":
        stray=int(rng.integers(0,8*s+1))
        results=[]
        twin=[]
        for launch in (0,1):
            side=np.zeros(n,dtype=bool)
            if enabled and launch:
                side[:8*s]=True
            # A launch-dependent false detector with no actual crossing.
            twin.append(stray+launch*8*s)
            side[n-stray:]=True
            results.append(int(side.sum()))
    elif kind=="R":
        # Enumerate four equally weighted pairs. Full replay reuses the
        # first bit. A refreshed sample has all four joint outcomes.
        seed=np.arange(n)%4
        a=seed//2
        results=[]
        twin=[]
        for restore in (0,1):
            b=a if restore and not enabled else seed%2
            results.append(int((a!=b).sum()))
            # An inaccessible deterministic two-bit tape outside the reset.
            twin.append(int(np.isin(seed,(1,2)).sum()))
        # Common additive count offset. It affects both readings equally.
        d=int(rng.integers(0,16*s+1))
        results=[v+d for v in results]
        twin=[v+d for v in twin]
    elif kind=="E":
        # Uniform mixture over a randomly drawn list of local strategies.
        local=rng.integers(0,2,(n,4))
        results=[]
        twin=[]
        for x,y in ((0,0),(0,1),(1,0),(1,1)):
            if enabled:
                # A symmetric joint count table with equal, unbiased margins.
                counts=s*np.array([[14,2],[2,14]])
                if x and y:
                    counts=counts[:,::-1]
                assert np.all(counts>0) and np.all(counts.sum(axis=0)==n//2)
                assert np.all(counts.sum(axis=1)==n//2)
                results.append(int(counts.trace()))
                # One bit of communication: the second site receives x.
                index=np.arange(n)
                a=index%2
                b=a^(x&y)^((index//2)%8==0).astype(int)
                other=np.bincount(2*a+b,minlength=4).reshape(2,2)
                assert np.array_equal(other,counts)
                twin.append(int((a==b).sum()))
            else:
                results.append(int((local[:,x]==local[:,2+y]).sum()))
    else:
        raise ValueError(kind)
    if enabled:
        assert results==twin
    return results
