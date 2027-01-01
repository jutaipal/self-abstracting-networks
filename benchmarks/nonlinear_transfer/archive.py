"""Charge actual PFX1 bodies minus sign bits, plus rules, framing and rANS."""
import struct
import numpy as np
from san.hasa.prefix_return import _encode, direct_record, fit
from san.hasa.switch_reader import kernel, decode, TAIL, SIGN
from benchmarks.residual_transfer.study import compare
from .discover import sign_data, encode_signs


class Archive:
    def __init__(self, models):
        self.models = models
        records = list(map(direct_record,models))
        book = fit(records,3)
        self.header = book.header(len(models))
        self.data = []
        self.signs = list(map(sign_data,models))
        self.grams = {}
        self.base = bytearray(self.header)
        mask = np.ones(TAIL*8,bool)
        mask[SIGN] = False
        table = book.table()
        for r in records:
            body = _encode(r,3,*table)
            self.base.extend(body)
            bits = np.unpackbits(np.frombuffer(body[-TAIL:],np.uint8),bitorder="little")
            reduced = body[:-TAIL]+np.packbits(bits[mask],bitorder="little").tobytes()
            if len(reduced)!=len(body)-768:
                raise ArithmeticError("wrong sign bill")
            self.data.append(reduced)

    def pack(self,put,choice,extra=b"",seed=0,check=True):
        rule = tuple(choice["rule"])
        prob = np.array(choice["prob"])
        if rule not in self.grams:
            self.grams[rule] = [kernel(n,rule) for n in self.models]
        chunks = [b"SW01",bytes(rule),bytes(choice["prob"]),
                  struct.pack("<HH",seed,len(extra)),extra,self.header]
        for data,g,s in zip(self.data,self.grams[rule],self.signs):
            if seed:
                p = np.random.default_rng(seed).permutation(96)
                g = np.tril((g+g.T)[np.ix_(p,p)],-1)
            code = encode_signs(put,g,s,prob)
            chunks.extend((struct.pack("<HH",len(data),len(code)),data,code))
        blob = b"".join(chunks)
        if check:
            restored = decode(blob)
            if len(restored)!=len(self.models):
                raise ArithmeticError("lost model")
            for a,b in zip(restored,self.models):
                compare(a,b)
        return blob
