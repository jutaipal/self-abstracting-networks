"""Deploy frozen expression and threshold. Inputs are preview scores alone."""
import struct
import numpy as np


def columns(z):
    z = np.asarray(z,dtype=float)
    ordered = np.sort(z,axis=-1)
    return (ordered[..., -1],ordered[..., -2],ordered[..., -3],ordered[...,0],
            z.mean(-1),z.std(-1))


def select(code,z):
    threshold, = struct.unpack_from('<d',code)
    values = columns(z)
    stack = []
    for i in code[8:]:
        if i<6:
            stack.append(values[i])
        elif i==6:
            stack.append(abs(stack.pop()))
        elif i in (7,8,9,10):
            b,a = stack.pop(),stack.pop()
            stack.append((np.add,np.subtract,np.multiply,np.maximum)[i-7](a,b))
        else:
            raise ValueError("invalid opcode")
    if len(stack)!=1 or not np.isfinite(threshold) or not np.isfinite(stack[0]).all():
        raise ValueError("bad boundary")
    return stack[0]<=threshold


def uncertain(z, err):
    i = z.argmax(-1)
    rows = np.arange(len(i))
    upper = z+err
    upper[rows,i] = -np.inf
    return z[rows,i]-err[rows,i] <= upper.max(-1)
