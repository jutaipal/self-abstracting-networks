"""PFX1 exact reader. Only NumPy and the existing dense network runtime."""
import struct
import numpy as np
from .neural_archive import DenseReLU, _unpack


def decode_collection(blob):
    if not isinstance(blob, bytes) or len(blob) > 64*1024**2:
        raise ValueError("expected bytes, at most 64 MiB")
    buf = memoryview(blob)

    def take(n):
        nonlocal buf
        if n > len(buf):
            raise ValueError("truncated PFX1")
        data, buf = buf[:n], buf[n:]
        return data

    def packed(n, width):
        return _unpack(take((n*width+7)//8),n,width)[0]

    magic, count, b, k = struct.unpack("<4sHBH",take(9))
    if magic != b"PFX1" or not count or b > 4 or not 2 <= k <= (256 << b)+1:
        raise ValueError("bad book dimensions")
    entries = list(struct.iter_unpack("<HB",take(3*k)))
    values = np.asarray([x for x,_ in entries],np.uint32)
    lengths = [n for _,n in entries]
    if (lengths != sorted(lengths) or lengths[0]<1 or lengths[-1]>32
            or len(set(values))!=k or 65535 not in values
            or np.any((values >= 256 << b) & (values != 65535))
            or sum(1 << (32-n) for n in lengths) != 1 << 32):
        raise ValueError("invalid prefix tree")
    levels = np.bincount(lengths)
    result, total = [],0
    for _ in range(count):
        divisor, m = struct.unpack("<IB",take(5))
        if not 1 <= m <= 32:
            raise ValueError("invalid layer count")
        widths = struct.unpack("<"+"H"*(m+1), take(2*(m+1)))
        sizes = [(i+1)*j for i,j in zip(widths,widths[1:])]
        n = sum(sizes)
        total += n
        if not min(widths) or total > 4_000_000:
            raise ValueError("excessive shape")
        bit_count, = struct.unpack("<I",take(4))
        if not n <= bit_count <= n*lengths[-1]:
            raise ValueError("invalid head length")
        bits = np.unpackbits(np.frombuffer(take((bit_count+7)//8),np.uint8))
        head = np.empty(n,np.uint32)
        indices, state = np.arange(n), np.zeros(n,np.int64)
        offset = position = 0
        for leaves in levels[1:]:
            end = position + len(indices)
            if end > bit_count:
                raise ValueError("short head stream")
            state = 2*state+bits[position:end]
            hit = state < leaves
            head[indices[hit]] = values[offset+state[hit]]
            indices, state = indices[~hit], state[~hit]-leaves
            position, offset = end, offset+leaves
        if len(indices) or position != bit_count or bits[position:].any():
            raise ValueError("bad prefix termination")
        missing = head == 65535
        head[missing] = packed(int(missing.sum()),8+b)
        tail = packed(n,24-b)
        mask = (1 << (23-b))-1
        words = (head << (23-b)) | (tail & mask) | ((tail >> (23-b)) << 31)
        matrices = [x.reshape(i+1,j) for x,i,j in zip(
            np.split(words.view(np.float32),np.cumsum(sizes)[:-1]),widths,widths[1:])]
        result.append(DenseReLU(tuple(a[:-1] for a in matrices),tuple(a[-1] for a in matrices),divisor))
    if buf:
        raise ValueError("trailing collection bytes")
    return tuple(result)
