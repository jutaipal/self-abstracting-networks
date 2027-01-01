"""Charge CI01 vs the previous numerical baseline, verifying actual bytes."""
from pathlib import Path
import json
import struct
import sys
import zlib
import numpy as np
from san.hasa import prefix_reader,interaction_reader as reader
from san.hasa.prefix_return import direct_record, fit, _encode
from benchmarks.recipient_transfer.prepare import blocks, store, sha
from benchmarks.residual_transfer.study import compare
from benchmarks.nonlinear_transfer.discover import encoder
from .train import TRAINED,NEGATIVE,load
from .calibrate import covariates
from .induce import unpack


class Collection:
    def __init__(self,models):
        self.models = models
        recs = [direct_record(m) for m in models]
        book = fit(recs,3)
        table = book.table()
        self.header = book.header(len(recs))
        self.reduced = []
        bodies = []
        for r in recs:
            if r.widths!=reader.WIDTHS:
                raise ValueError("wrong architecture")
            body = _encode(r,3,*table)
            bodies.append(body)
            x = np.unpackbits(np.frombuffer(body[-reader.TAIL:],np.uint8),bitorder="little")
            cut = body[:-reader.TAIL]+np.packbits(x[reader.KEEP],bitorder="little").tobytes()
            if len(cut)!=len(body)-reader.REMOVE:
                raise ArithmeticError("incorrect tail length")
            self.reduced.append(cut)
        self.pooled = self.header+b"".join(bodies)

    def pack(self,put,mode,prior,features,extra=b"",seed=0):
        fields = [struct.pack("<4sBHB",b"CI01",mode,seed,len(extra)),bytes(prior),extra,self.header]
        probs = np.asarray(prior)
        for body,record in zip(self.reduced,features,strict=True):
            signs,odds = [],[]
            for g,s in record:
                p,c = reader.context(reader.causal(g,seed),s)
                signs.append(s.ravel())
                odds.append((128+p*(probs[c]-128)).ravel())
            payload = put(np.concatenate(signs),np.concatenate(odds))
            fields.extend((struct.pack("<HH",len(body),len(payload)),body,payload))
        return b"".join(fields)


def cost(out):
    charges = []
    for lib in (prefix_reader,reader):
        src = Path(lib.__file__).read_bytes()
        zipped = zlib.compress(src,9)
        body = struct.pack("<I",len(zipped))+zipped
        assert zlib.decompress(body[4:])==src
        (out/(lib.__name__.split(".")[-1]+".bin")).write_bytes(body)
        charges.append(len(body))
    return charges


def panel(out,keys,name,charges,put,bins,bits):
    nets = load(out,keys)
    data = Collection(nets)
    x = blocks()[0]["test"][0]
    shift = np.zeros_like(x).reshape(-1,8,8)
    shift[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    checks = {}
    def bill(blob,base=False,verify=False):
        ans = dict(size=len(blob),full=len(blob)+(charges[0] if base else sum(charges)),sha=sha(blob))
        if verify:
            networks = (prefix_reader.decode_collection if base else reader.decode)(blob)
            for k,m,n in zip(keys,nets,networks,strict=True):
                compare(m,n)
                checks[k] = {}
                for tag,z in (("original",x),("shifted",shift.reshape(-1,64))):
                    logits = m.logits(z).tobytes()
                    if logits!=n.logits(z).tobytes():
                        raise AssertionError("changed prediction")
                    checks[k][tag] = sha(logits)
        return ans
    scores = dict(pooled=bill(data.pooled,True,True))
    book = bytes([len(bits)])+np.packbits(np.array(list(bits),np.uint8)).tobytes()
    program = unpack(bits)
    for mode,key in enumerate(("weights","joint","continuous")):
        values = [covariates(m,mode,program) for m in nets]
        prior = bins[str(mode)]["prob"]
        def pack(extra=b"",seed=0):
            return data.pack(put,mode,prior,values,extra,seed)
        scores[key] = bill(pack(),verify=True)
    # Mode 2, same correction as a direct calculation, plus writer provenance.
    retained = pack(book)
    scores["retained"] = bill(retained,verify=True)
    (out/(name+".bin")).write_bytes(retained)
    null = {k:bill(pack(book,k),verify=k in (41001,41099)) for k in range(41001,41100)}
    rank = (1+sum(d["full"]<=scores["retained"]["full"] for d in null.values()))/100
    print(name,{k:(v["size"],v["full"]) for k,v in scores.items()},
          "rank",rank,"best null",min(t["full"] for t in null.values()),flush=True)
    return dict(scores=scores,rank=rank,null=null,checks=checks)


def run(out):
    charges = cost(out)
    put = encoder()
    bins = json.loads((out/"bins.json").read_text())
    bits = (out/"writer.txt").read_text().strip()
    result = dict(charges=charges,raw_sign_bytes=reader.REMOVE)
    for name,keys in (("trained",TRAINED),("permuted",NEGATIVE)):
        result[name] = panel(out,keys,name,charges,put,bins,bits)
    store(out/"storage.json",result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
