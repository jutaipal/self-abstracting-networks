"""Exact finite-response cost, conditional and with side information charged."""
from pathlib import Path
import struct
import sys
import zlib
import numpy as np
from san.hasa import prefix_reader
from san.hasa.prefix_return import fit,direct_record,encode_collection
from .archive import compiler,conditional,tails,reader,part_rule,source,stats,direct
from .panels import panel,observe,store,read,sha,GROUPS
from .score import codes


def raw(y):
    n,m,d = y.shape
    assert d==10
    stream = struct.pack("<4sHH",b"RAW1",n,m)+y.astype("<f4").tobytes()
    return stats(stream,0)


def direct_options(put,y,charge):
    raw_cost = raw(y)
    blob = direct(put,y)
    # A favourable bit-plane Deflate control, even giving it a free reader.
    flat = np.unpackbits(y.ravel().view(np.uint8)).reshape(-1,32).T
    zipped = zlib.compress(np.packbits(flat).tobytes(),9)
    assert zlib.decompress(zipped)==np.packbits(flat).tobytes()
    return dict(raw=raw_cost,logistic=stats(blob,charge),
                bitplanes=stats(struct.pack("<II",*y.shape[:2])+zipped,0)),blob


def run(out):
    put = compiler()
    rates = {}
    c = len(source(reader))
    extra = len(source(part_rule))
    (out/"reader.bin").write_bytes(source(reader))
    (out/"predictor.bin").write_bytes(source(part_rule))
    for group in GROUPS:
        nets,d = panel(group)
        x,_ = d[2]
        records = [direct_record(m) for m in nets]
        base = encode_collection(records,fit(records,3))
        check = prefix_reader.decode_collection(base)
        for a,b in zip(nets,check,strict=True):
            assert a.logits(x).tobytes()==b.logits(x).tobytes()
        summary = rates[group] = dict(network=stats(base,len(source(prefix_reader))),splits={})
        controls = read(out/(group+".json.gz"))["trials"]
        for key in ("centre","horizontal","checkerboard","vertical"):
            rules = codes(out,group,"horizontal" if key=="vertical" else key)
            p,y = observe(nets,x,key)
            assert controls[key]["part_hash"]==sha(p.tobytes())
            assert controls[key]["target_hash"]==sha(y.tobytes())
            if key=="centre":
                options,direct_code = direct_options(put,y,c)
                summary["direct"] = options
                (out/(group+"_direct.bin")).write_bytes(direct_code)
            sides = [direct(put,p[:,:,j]) for j in (0,1)]
            side = sum(map(len,sides))
            # Both score arrays and target have the same shape. Header and tail determine boundaries.
            combined = b"".join(struct.pack("<I",len(t))+t for t in sides)
            if key=="centre":
                (out/(group+"_parts.bin")).write_bytes(combined)
            fields = {}
            low = tails(y)
            for k,(rule,scale) in rules.items():
                payload = conditional(put,p,y,rule,scale,low)
                v = part_rule.restore(payload,p)
                if v.tobytes()!=y.tobytes():
                    raise ArithmeticError("float32 mismatch")
                if sha(part_rule.predict(rule,p).tobytes())!=controls[key]["prediction_hash"][k]:
                    raise ArithmeticError("prediction mismatch")
                fields[k] = dict(**stats(payload,c+extra),calibration=len(rule)+2,
                                 corrections=len(payload)-len(rule)-2,
                                 with_parts=len(payload)+c+extra+len(combined),
                                 with_network=len(payload)+c+extra+summary["network"]["total"])
                if key=="centre":
                    (out/(group+"_"+k+".bin")).write_bytes(payload)
            summary["splits"][key] = dict(costs=fields,part_bytes=len(combined),part_sha=sha(combined))
            print(group,key,"direct",[(k,v["total"]) for k,v in summary["direct"].items()],
                  {k:v["total"] for k,v in fields.items()},flush=True)
    store(out/"costs.json",rates)


if __name__=="__main__":
    run(Path(sys.argv[1]))
