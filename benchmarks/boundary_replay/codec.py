"""Nested precision and direct codes. No input examples used by weight encoder."""
import struct
from pathlib import Path
import hashlib
import zlib
import numpy as np
from san.hasa import prefix_reader, part_rule
from san.hasa.neural_archive import _pack, DenseReLU
from san.hasa.prefix_return import direct_record, fit, encode_collection, _encode
from . import reader, gate, deploy


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source(mod):
    raw = Path(mod.__file__).read_bytes()
    z = zlib.compress(raw,9)
    assert zlib.decompress(z)==raw
    return struct.pack('<I',len(z))+z


def fee(*mods):
    return sum(len(source(m)) for m in mods)


def prefix(nets):
    rows = list(map(direct_record,nets))
    options = [encode_collection(rows,fit(rows,b)) for b in range(5)]
    best = min(options,key=len)
    recovered = prefix_reader.decode_collection(best)
    for u,v in zip(nets,recovered,strict=True):
        assert same(u,v)
    return best,[len(b) for b in options]


def trim(net,p):
    def chop(x):
        words = x.view(np.uint32)
        return ((words >> (23-p)) << (23-p)).view(np.float32)
    return DenseReLU(tuple(map(chop,net.weights)), tuple(map(chop,net.biases)),net.divisor)


def same(a,b):
    r,s = direct_record(a), direct_record(b)
    return r.widths==s.widths and r.divisor==s.divisor and r.words.tobytes()==s.words.tobytes()


def nested(nets,p,f,b):
    rows = list(map(direct_record,nets))
    book = fit(rows,b)
    widths, codes = book.table()
    payload = [struct.pack('<4sHBB',b'BR01',len(rows),p,f),book.header(len(rows))[6:]]
    detail_bytes = 0
    for row in rows:
        w = row.words
        # Preserve exponent and b high fraction bits from the direct code.
        high = _encode(row,b,widths,codes)[: -((len(w)*(24-b)+7)//8)]
        front = ((w >> (23-p)) & ((1 << (p-b))-1)) | ((w >> 31) << (p-b))
        low = _pack((w >> (23-f)) & ((1 << (f-p))-1),f-p)
        payload.extend((struct.pack('<II',len(w),len(high)),high,_pack(front,1+p-b),low))
        detail_bytes += len(low)
    blob = b''.join(payload)
    pairs,a,c = reader.unpack_graph(blob)
    assert (a,c)==(p,f)
    for (net,tail),orig in zip(pairs,nets,strict=True):
        assert same(net,trim(orig,p))
        assert same(reader.finer(net,tail,p,f),trim(orig,f))
    return blob,detail_bytes


def pack(graph, code, rule=b'', guard=False):
    return struct.pack('<BBHH',1 if rule else 2,int(guard),len(code),len(rule))+code+rule+graph


def price(blob,reader_bytes,**fields):
    return dict(payload=len(blob),reader=reader_bytes,total=len(blob)+reader_bytes,
                sha=sha(blob),**fields)


def common(kind):
    if kind=='prefix':
        return fee(prefix_reader)
    if kind=='direct':
        return fee(prefix_reader,reader)
    return fee(prefix_reader,reader,deploy,gate)+(fee(part_rule) if kind=='parts' else 0)
