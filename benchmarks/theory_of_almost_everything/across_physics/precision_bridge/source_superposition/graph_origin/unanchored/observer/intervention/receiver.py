"""Shared decoder. No simulator, calibration file, case ordering or true labels."""
from itertools import product
import numpy as np


def features(normals):
    n = np.asarray(normals,dtype=float)
    x,y,z = (n/np.linalg.norm(n,axis=1,keepdims=True)).T
    return np.array([np.ones(len(n)),x*x,y*y,x*y,x*z,y*z]).T


def receive(bits,normals):
    if len(bits)<6 or set(bits)-{"0","1"}:
        raise ValueError("bad alphabet")
    use = [i for i in range(6) if bits[i]=="1"]
    end = 6+4*len(use)
    pos = end
    coefficients = []
    for i in range(6,end,4):
        level = (int(bits[i+1:i+4],2)-4)/2
        if bits[i]=="1":
            level *= 1 if bits[pos]=="1" else -1
            pos += 1
        coefficients.append(level)
    if len(bits)!=pos:
        raise ValueError("invalid payload length")
    return features(normals)[:,use]@coefficients


def transmit(rule,normal,reading):
    count = sum(int(rule[i]) for i in range(6,len(rule),4))
    alternatives = ["".join(p) for p in product("01",repeat=count)]
    return min(alternatives,key=lambda s:abs(receive(rule+s,[normal])[0]-reading))
