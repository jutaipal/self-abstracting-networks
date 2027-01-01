"""Independent framing and bit-by-bit verification of all selected MDL lengths."""
import gzip
import json
import numpy as np
from data import ROOT,STEP,read,save
from relations import WIDTH,P,parse,affine,inverse,roots
from forward import GAIN_BITS,EDGE,decode,response
from san.hasa.urhasa.empirical import CODE,LANG,SOURCE

KINDS = ("zero","copy","pooled","table","typed")
REL = ("zero","copy","rule")


def grid(x):
    return np.rint(np.clip(x,-64.,64.)/STEP).astype(np.int64)


def emit(k,predict,actual):
    bits = [format(k,"05b")]
    for r in (np.rint(actual/STEP).astype(np.int64)-grid(predict)).ravel():
        z = 2*int(r) if r>=0 else -2*int(r)-1
        bits.append("0"*(z>>k)+"1")
        if k:
            bits.append(format(z%(1<<k),f"0{k}b"))
    return "".join(bits)


class Reader:
    def __init__(self,bits):
        self.bits = bits
        self.at = 0

    def take(self,k):
        start = self.at
        self.at += k
        if self.at>len(self.bits):
            raise ValueError("truncated")
        return self.bits[start:self.at]

    def integer(self,k):
        return int(self.take(k) or "0",2)

    def coeffs(self):
        mask = self.take(WIDTH)
        return mask+self.take(mask.count("1")*P)

    def program(self):
        # Prefix code, so no extra field indicating where the writer ends.
        for size in range(1,len(self.bits)-self.at+1):
            code = self.bits[self.at:self.at+size]
            try:
                CODE.decode(code,SOURCE,LANG)
            except ValueError as err:
                if "truncated" not in str(err):
                    raise
                continue
            return self.take(size)
        raise ValueError("missing program")

    def reconstruct(self,guess):
        k = self.integer(5)
        out = grid(guess)
        for j in range(out.size):
            end = self.bits.index("1",self.at)
            q = end-self.at
            self.at = end+1
            z = (q<<k)+self.integer(k)
            out.flat[j] += z//2 if z%2==0 else -1-z//2
        return out*STEP

    def forward(self,x,ij,g,observed):
        kind = KINDS[self.integer(3)]
        record = dict(kind=kind,observed=observed)
        if kind not in ("copy","zero"):
            record.update(base=self.integer(3),program=self.program(),
                          numbers=self.take(GAIN_BITS*(len(EDGE) if kind=="table" else 1)),
                          parameters=self.coeffs() if kind=="typed" else "")
        return self.reconstruct(decode(record,x,ij,g))

    def relation(self):
        family = REL[self.integer(2)]
        return dict(family=family,packet=self.coeffs() if family=="rule" else "")

    def joint(self,x,ij,xy):
        # Only x and measured x/y coordinates of the first exit are shared.
        p,h = self.relation(),self.relation()
        i,j = ij.T
        a = x[np.arange(len(x)),i]
        if h["family"]=="rule":
            lo,hi = roots(parse(h["packet"])[None],x,i,j,xy-a[:,:2],affine(p))
            low = np.array(list(self.take(len(x))))=="1"
            guess = np.where(low,lo[0],hi[0])
        else:
            guess = a[:,2] if h["family"]=="copy" else np.zeros(len(x))
        u = np.column_stack((xy,self.reconstruct(guess)))
        if p["family"]=="rule":
            guess = inverse(parse(p["packet"])[None],x,i,j,u-a)[0]
        else:
            guess = x[np.arange(len(x)),j] if p["family"]=="copy" else np.zeros_like(a)
        return np.vstack([u,self.reconstruct(guess)])


def forward_packet(model,x,ij,g,target):
    header = format(KINDS.index(model["kind"]),"03b")
    if model["program"]:
        header += format(model["base"],"03b")+model["program"]+model["numbers"]+model["parameters"]
    residual = emit(model["k"],decode(model,x,ij,g),target)
    assert len(header)==model["model"] and len(residual)==model["data"]
    return header+residual


def joint_packet(p,h,x,ij,u,v):
    header = "".join(format(REL.index(r["family"]),"02b")+r["packet"] for r in (p,h))
    assert len(header)==p["model"]+h["model"]
    i,j = ij.T
    a = x[np.arange(len(x)),i]
    branch = ""
    if h["family"]=="rule":
        lo,hi = roots(parse(h["packet"])[None],x,i,j,u-a,affine(p))
        low = abs(lo[0]-u[:,2])<abs(hi[0]-u[:,2])
        branch = "".join(map(str,low.astype(int)))
        guess = np.where(low,lo[0],hi[0])
    else:
        guess = a[:,2] if h["family"]=="copy" else np.zeros(len(x))
    first = branch+emit(h["k"],guess,u[:,2])
    if p["family"]=="rule":
        guess = inverse(parse(p["packet"])[None],x,i,j,u-a)[0]
    else:
        guess = x[np.arange(len(x)),j] if p["family"]=="copy" else np.zeros_like(a)
    second = emit(p["k"],guess,v)
    assert len(first)==h["data"] and len(second)==p["data"]
    return header+first+second


def main():
    models = json.loads(gzip.decompress((ROOT/"models.json.gz").read_bytes()))
    outcomes = []
    for model in models:
        d = read(model["seed"],"select",model["mode"],model["sigma"])
        x,_,ij,g = d
        target = response(d)
        u,v = np.split(target,2)
        for key in ("joint","blind","forward"):
            if key=="joint":
                bits = joint_packet(model["vector"],model["scalar"],x,ij,u,v)
                reader = Reader(bits)
                result = reader.joint(x,ij,u[:,:2])
            else:
                bits = forward_packet(model[key]["best"],x,ij,g,target)
                reader = Reader(bits)
                result = reader.forward(x,ij,g,key=="forward")
            assert np.array_equal(result,target)
            assert len(bits)==reader.at
            outcomes.append(dict(seed=model["seed"],mode=model["mode"],sigma=model["sigma"],
                        channel=key,verified_bits=len(bits)))
    save("wire.tsv",outcomes)
    print(len(outcomes),"lossless packets",sum(t["verified_bits"] for t in outcomes),"verified bits")


if __name__=="__main__":
    main()
