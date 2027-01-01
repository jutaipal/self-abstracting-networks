"""Measure both framed collections. The decoder extension is data, never eval'd."""
import io
import json
from pathlib import Path
import struct
import sys
import zipfile
import zlib

from san.hasa import decode_residual, encode_residual
from benchmarks.residual_transfer.study import compare, rounded
from .prepare import models, sha, read, store
from .decoder import decode

PANELS = ("original","repeat","exchanged")


def frame(items,extension=b""):
    result = [struct.pack("<4sI",b"EXT1" if extension else b"LOC1",len(items)),extension]
    for item in items:
        result.extend((struct.pack("<I",len(item)),item))
    return b"".join(result)


def unpack(blob):
    f = io.BytesIO(blob)
    def item():
        n, = struct.unpack("<I",f.read(4))
        b = f.read(n)
        if len(b)!=n:
            raise ValueError("truncated block")
        return b
    tag,count = struct.unpack("<4sI",f.read(8))
    if tag==b"EXT1":
        if zlib.decompress(item())!=Path(__file__).with_name("decoder.py").read_bytes():
            raise ValueError("unknown source")
        fn = decode
    elif tag==b"LOC1":
        fn = decode_residual
    else:
        raise ValueError("unknown collection")
    values = [fn(item()) for _ in range(count)]
    if f.read():
        raise ValueError("trailing data")
    return values


def run(out):
    result = {}
    extension = (out/"decoder.bin").read_bytes()
    targets = read(out/"targets.json.gz")
    for kind in ("primary","fine"):
        local,online = [],[]
        refs = []
        order = []
        owners = {}
        for panel in PANELS:
            for k,model in models(out,panel).items():
                p = targets[str(k)][kind][-1]["precision"]
                refs.append(rounded(model,p))
                local.append(encode_residual(model,p)[0])
                with zipfile.ZipFile(out/f"{k}.zip") as z:
                    online.append(z.read(kind+".rct"))
                order.append(k)
                owners[k] = panel
        base,full = frame(local),frame(online,extension)
        for blob in (base,full):
            ms = unpack(blob)
            if len(ms)!=len(refs):
                raise ValueError("missing models")
            for m,v in zip(ms,refs):
                compare(m,v)
        suffix = "_nulls" if kind=="primary" else "_fine_controls"
        draws = {g:read(out/(g+suffix+".json.gz")) for g in PANELS}
        framing = len(base)-sum(map(len,local))
        nulls = {}
        for name,start in (("units",1),("weights",100)):
            values = []
            for i in range(start,start+99):
                # Allow the null to use either code for free, including the decoder.
                values.append(framing+sum(min(len(b),draws[owners[k]][str(i)][str(k)]["bytes"])
                                          for k,b in zip(order,local)))
            nulls[name] = dict(minimum=min(values),maximum=max(values),
                               p=(1+sum(x<=len(full) for x in values))/100)
        result[kind] = dict(order=order,framing=framing,extension=len(extension),local=len(base),
                            bundle=len(full),net=len(base)-len(full),sha=sha(full),nulls=nulls)
        if kind=="fine":
            (out/"fine.bin").write_bytes(full)
        print(kind,result[kind],flush=True)
    store(out/"bundle.json",result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
