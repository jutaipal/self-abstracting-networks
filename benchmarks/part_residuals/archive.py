"""Emit and validate self-contained or conditional response streams."""
import ctypes
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib
import numpy as np
from san.hasa import logit_stream as reader
from san.hasa import part_rule
from .panels import store,sha


def compiler():
    with tempfile.TemporaryDirectory() as temp:
        dst = Path(temp)/"pack.so"
        subprocess.run(["gcc","-O2","-Wall","-Wextra","-Werror","-std=c11","-shared","-fPIC",
                        str(Path(__file__).with_name("pack.c")),"-o",str(dst)],check=True)
        fn = ctypes.CDLL(str(dst)).pack
        u = np.ctypeslib.ndpointer(dtype=np.uint32,ndim=1,flags="C_CONTIGUOUS")
        fn.argtypes = [u,u,ctypes.c_size_t,np.ctypeslib.ndpointer(dtype=np.uint8,ndim=1)]
        fn.restype = ctypes.c_size_t
    def pack(base,f):
        dst = np.empty(3*len(f)+4,np.uint8)
        n = fn(base.astype(np.uint32),f.astype(np.uint32),len(f),dst)
        if not 4<=n<=len(dst):
            raise ArithmeticError("encoder failure")
        return dst[-n:].tobytes()
    return pack


def tails(y):
    raw = np.frombuffer(y.astype("<f4").tobytes(),np.uint8)
    bits = np.unpackbits(raw,bitorder="little").reshape(-1,32)
    return np.packbits(bits[:,:21].ravel(),bitorder="little").tobytes()


def emit(pack,y,mean,scale,low):
    n,m,d = y.shape
    if y.dtype!=np.float32 or d!=10 or mean.shape!=y.shape:
        raise ValueError("wrong logits")
    raw = y.ravel().view(np.uint32)>>21
    head = np.where(raw>=1024,2047-raw,raw+1024).astype(int)
    table,rows = reader.index(mean,scale)
    a = table[rows,head]
    b = table[rows,head+1]
    return struct.pack("<4sHHB",b"LS01",n,m,scale)+low+pack(a,b-a)


def direct(pack,y):
    # Select a scale on the object being sent. Its index is one byte on the wire.
    mean = np.zeros_like(y,dtype=float)
    low = tails(y)
    s = np.clip(round(np.sqrt(np.mean(y.astype(float)**2))*16*np.sqrt(3)/np.pi),1,255)
    trial = range(max(1,int(s)-8),min(255,int(s)+8)+1)
    code = min((emit(pack,y,mean,k,low) for k in trial),key=len)
    assert reader.decode(code).tobytes()==y.tobytes()
    return code


def source(lib):
    raw = Path(lib.__file__).read_bytes()
    body = zlib.compress(raw,9)
    assert zlib.decompress(body)==raw
    return struct.pack("<I",len(body))+body


def stats(blob,cost):
    return dict(payload=len(blob),reader=cost,total=cost+len(blob),sha=sha(blob))


def conditional(pack,parts,y,rule,scale,low):
    guess = part_rule.predict(rule,parts)
    raw = emit(pack,y,guess,scale,low)
    return struct.pack("<H",len(rule))+rule+raw
