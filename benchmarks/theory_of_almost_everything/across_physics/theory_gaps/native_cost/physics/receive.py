"""Shared receiver for the existing executable prediction records and archive.
Three wire formats for the term lists. No label or fitting imports.
"""
from pathlib import Path
import struct
from wire import DESIGN, inputs, vocab, unpack, varint, program_bytes

IDS = {name:i for i,name in enumerate(vocab(list(inputs(DESIGN))))}
WIDTH = (len(IDS)-1).bit_length()
MODES = ("table", "packed", "names")


def emit(mode, p):
    if mode == "table":
        return program_bytes(p, IDS, False)
    if mode == "names":
        return varint(len(p))+b"".join(varint(len(s))+s.encode("ascii") for s in p)
    if mode != "packed":
        raise ValueError(mode)
    bits = 0
    for s in p:
        bits = (bits << WIDTH) | IDS[s]
    return varint(len(p))+bits.to_bytes((WIDTH*len(p)+7)//8,"big")


def translate(buf):
    mode = MODES[buf[0]]
    plain = bytearray(buf[1:3])
    pos = 3
    def take(n):
        nonlocal pos
        s = buf[pos:pos+n]
        if len(s) != n:
            raise ValueError("truncated record")
        pos += n
        return s
    def read():
        k = 0
        for i in range(10):
            t = take(1)[0]
            k += (t&127) << (7*i)
            if t < 128:
                return k
        raise ValueError("length field")
    symbols = list(IDS)
    for _ in range(plain[1]):
        n = read()
        if mode == "table":
            p = [symbols[int.from_bytes(take(2),"little")] for j in range(n)]
        elif mode == "packed":
            bits = int.from_bytes(take((WIDTH*n+7)//8),"big")
            if bits >> (WIDTH*n):
                raise ValueError("padding")
            p = [symbols[(bits >> (WIDTH*j)) & ((1<<WIDTH)-1)] for j in reversed(range(n))]
        else:
            p = [take(read()).decode("ascii") for j in range(n)]
        plain.extend(program_bytes(p, IDS, False))
    return bytes(plain)+buf[pos:]


def archive(buf):
    return dict(unpack(translate(buf)))


def bundle(paths):
    # Public path order, self-delimiting count and sized UTF-8 files.
    parts = [Path(p).read_bytes() for p in paths]
    return struct.pack("<I",len(parts))+b"".join(struct.pack("<I",len(b))+b for b in parts)
