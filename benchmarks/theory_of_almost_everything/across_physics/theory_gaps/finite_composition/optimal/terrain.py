"""Finite ticket apparatus and independent labels. No solver import."""
from itertools import product
import numpy as np


def instrument(scale):
    # One canonical population for each gate and setting. Repeat whole
    # populations. Every binary channel has positive and negative tickets.
    n = 16*scale
    lamp = np.array([[(r//(2**i))%2 for i in range(4)] for r in range(16)])
    cut = np.where(lamp,14,2) * scale
    ticket = np.arange(n)
    signal = ticket < cut[:,:,None]
    emitted = signal.sum(2)
    shutter = emitted + scale*np.array([0,1,1,2])  # two small disjoint pools
    transmission = (~signal).sum(2)
    # Fixed hidden ticket for a given run. Quantization at half height.
    successor = signal[:,:,8*scale]
    # Joint output constructed with a shared ticket and a signal carrying
    # the first party's setting. Both local margins are exactly balanced.
    a = (ticket % 2).astype(bool)
    b = np.where(signal, a, ~a)
    joint = np.stack([((a==i) & (b==j)).sum(2)
                      for i,j in product(range(2),repeat=2)],axis=-1)
    assert (joint>0).all() and np.all(joint.sum(2)==n)
    assert np.all(joint[:,:,0]+joint[:,:,1]==n//2)
    assert np.all(joint[:,:,0]+joint[:,:,2]==n//2)
    agree = joint[:,:,0]+joint[:,:,3]
    assert (agree==emitted).all()
    counts = np.stack([shutter,transmission,emitted,agree])
    for data,total in zip(counts,[n+2*scale,n,n,n]):
        assert np.all((0<data) & (data<total))

    # Find every orientation where actual agreement beats every common
    # list of local assignments. No parity formula used by this evaluator.
    local = np.array([[u==v for u in (p,q) for v in (r,s)]
                      for p,q,r,s in product(range(2),repeat=4)])
    wins = []
    for orientation in product(range(2),repeat=4):
        actual = np.where(orientation,agree,n-agree).sum(1)
        bound = n*(local==orientation).sum(1).max()
        wins.append(actual>bound)
    s = shutter[:,3]-shutter[:,1] != shutter[:,2]-shutter[:,0]
    t = (transmission[:,1::2]>transmission[:,::2]).any(1)
    r = np.any(successor[:,::2]!=successor[:,1::2],axis=1)
    e = np.any(wins,axis=0)
    return counts, np.stack([s,t,r,e])


def population():
    # Generate in Cartesian order, then derive the training key solely
    # from observed counts. Each instrument contributes three binary digits.
    counts, target = instrument(1)
    for scale in (2,5,17,31):
        replicated, flags = instrument(scale)
        assert np.array_equal(counts*scale,replicated)
        assert np.array_equal(target,flags)
    rows = np.indices((16,)*4).reshape(4,-1).T
    outputs = counts[np.arange(4),rows]
    flags = target[np.arange(4),rows]
    level = outputs > 8
    level[:,1] = ~level[:,1]  # retained rather than transmitted
    key = (level[:,:,:3].reshape(-1,12) * (2**np.arange(12))).sum(1)
    withheld = (level[:,:,3]*(2**np.arange(4))).sum(1)
    order = np.argsort(key*16+withheld)
    assert np.array_equal((key*16+withheld)[order],np.arange(len(order)))
    def ordered(x):
        return x[order].reshape(4096,16,*x.shape[1:])
    return ordered(rows),ordered(outputs),ordered(flags)
