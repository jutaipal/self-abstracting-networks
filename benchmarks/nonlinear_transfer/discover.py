"""Compile observed response tables, then re-enter search after the price reversal."""
from pathlib import Path
import ctypes
import itertools
import struct
import subprocess
import tempfile

import numpy as np

from san.hasa.urhasa import Language, Op, UrHASA, Writer, learn
from san.hasa.switch_reader import kernel, contexts, SIGN, TAIL
from san.hasa.edge_program import read_program
from benchmarks.residual_transfer.study import compare
from benchmarks.weighted_translation.study import dispatch, probes, sha

PAIRS = tuple(itertools.product((0,1), repeat=2))
NAND = Language.finite("single gate",(0,1),[Op("N",2,lambda x,y:1-x*y)])


def encoder():
    """Compile the small integer entropy kernel in a temporary directory."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"ans.so"
        subprocess.run(["gcc","-O2","-shared","-fPIC","-std=c11","-Wall","-Wextra","-Werror",
                        str(Path(__file__).with_name("encode.c")),"-o",str(out)],check=True)
        fn = ctypes.CDLL(str(out)).put
        ptr = np.ctypeslib.ndpointer(dtype=np.uint8,ndim=1,flags="C_CONTIGUOUS")
        fn.argtypes = [ptr,ptr,ctypes.c_size_t,ptr]
        fn.restype = ctypes.c_size_t

    def put(sign,p):
        vec = np.ascontiguousarray(sign>0,dtype=np.uint8).ravel()
        prob = np.ascontiguousarray(p,dtype=np.uint8).ravel()
        if len(vec)!=len(prob) or np.any(prob==0):
            raise ValueError("bad symbol probabilities")
        output = np.empty(len(vec)+4,np.uint8)
        offset = fn(vec,prob,len(vec),output)
        return output[offset:].tobytes()
    return put


def truth(flags):
    return sum(x.astype(np.uint8)<<i for i,x in enumerate(flags))


def intervention(net,x):
    """Four presentations. x is [4, examples, pixels] in model input units."""
    result = []
    for w,b in zip(net.weights[:2],net.biases[:2]):
        x = np.maximum(x @ w.astype(float)+b,0)
        result.append((truth(x>0),x))
    return result


def counts(net):
    i,j = np.triu_indices(64,1)
    src = np.eye(64)
    blank = np.zeros((len(i),64))
    x = np.stack([blank,src[j],src[i],src[i]+src[j]])
    return np.array([np.bincount(t.ravel(),minlength=16) for t,_ in intervention(net,x)])


def source(freq):
    ops = [Op(f"t{code}",2,lambda x,y,c=int(code):(c>>(2*x+y))&1)
           for code in np.flatnonzero(freq)]
    return Language.finite("observed switches",(0,1),ops)


def table(writer):
    """Compile the induced executable expressions to 4-bit lookup tables."""
    values = {}
    for op,rule in writer.rules.items():
        if rule is None:
            continue
        term = writer.write((op,0,1))
        code = sum(NAND.evaluate(term,x,y)<<i for i,(x,y) in enumerate(PAIRS))
        if code!=int(op[1:]):
            raise ArithmeticError("truth mismatch")
        values[code] = term
    return values


def report(w):
    return dict(missing=w.missing,rules=w.rules,definitions=w.program.definitions,
                code=w.encode(),stages=[dict(bits=s.bits,attempts=s.attempts,patterns=s.patterns)
                                         for s in w.history])


def recover(donors):
    """Freeze a writer on first-layer observations, before looking at layer two."""
    graphs,trace = {},{}
    first = np.zeros(16,dtype=int)
    for seed,net in donors.items():
        samples = probes(net)
        g,info = dispatch(net,(1,16),samples)
        if not info["gate"]["accepted"] or read_program(g).math_bits:
            raise ArithmeticError("graph proposal")
        graphs[seed] = g
        first += counts(read_program(g).dense())[0]
        trace[seed] = [info]
    src = source(first)
    pair = UrHASA.fit(src,NAND,max_ops=5,rounds=4,budget=256)
    writer = pair.forward
    if writer.missing:
        raise ArithmeticError("incomplete first-stage vocabulary")
    frozen = writer.encode()
    later = np.zeros(16,dtype=int)
    for seed,net in donors.items():
        literal,info = dispatch(graphs[seed],(16,1),probes(net))
        if not info["gate"]["accepted"] or read_program(literal).graph_bits:
            raise ArithmeticError("literal proposal")
        trace[seed].append(info)
        dense = read_program(literal).dense()
        compare(net,dense)
        later += counts(dense)[1]
        again,check = dispatch(literal,(1,16),probes(net))
        if again!=graphs[seed] or not check["gate"]["accepted"]:
            raise ArithmeticError("graph replay")
        trace[seed].append(check)
    restored = Writer.decode(frozen,src,NAND)
    target = source(later)
    warm = restored.transfer(target,max_ops=5,budget=256)
    cold = learn(target,NAND,max_ops=5,rounds=0,budget=256)
    full = learn(target,NAND,max_ops=5,rounds=4,budget=256)
    wide = learn(target,NAND,max_ops=6,rounds=0,budget=256)
    if table(restored)!=table(writer):
        raise ArithmeticError("retained rule mismatch")
    totals = dict(first=first.tolist(),second=later.tolist(),gates=trace,
                  writer=report(writer),reverse=report(pair.backward),warm=report(warm),
                  cold=report(cold),cold_abstract=report(full),cold_deeper=report(wide))
    # Retain the first and the transferred writer, with presence bitmaps
    # providing source order, including the arity-two table semantics.
    data = bytearray()
    for counts_,w in ((first,writer),(later,warm)):
        mask = sum(1<<int(i) for i in np.flatnonzero(counts_))
        bits = w.encode()
        data.extend(struct.pack("<HH",mask,len(bits)))
        data.extend(np.packbits(np.fromiter(map(int,bits),np.uint8)).tobytes())
    return table(warm),bytes(data),totals


def stats(g,signs):
    pred,level = contexts(g,signs)
    active = pred!=0
    total = np.bincount(level[active],minlength=8)
    correct = np.bincount(level[active & (pred==signs)],minlength=8)
    return total,correct


def probabilities(count,hit):
    return np.clip(np.rint(256*(hit+1)/(count+2)),128,255).astype(int)


def sign_data(net):
    return np.where(np.signbit(net.weights[1]),1,-1)


def encode_signs(put,g,signs,prob):
    pred,level = contexts(g,signs)
    return put(signs,128+pred*(prob[level]-128))


def candidates(operations):
    # Nonzero second difference excludes projections and constants.
    for code in sorted(operations):
        f = [(code>>i)&1 for i in range(4)]
        if f[0]-f[1]-f[2]+f[3]:
            for a,b in itertools.permutations((1,2,3),2):
                yield (2,a,b,code)


def select(donors,put,operations):
    """Minimize leave-one-donor-out sign bytes. Keep all tried scores."""
    results = []
    for rule in [(0,0,0,0),(1,0,0,0),*candidates(operations)]:
        cases = [(kernel(n,rule),sign_data(n)) for n in donors.values()]
        values = np.array([stats(g,s) for g,s in cases])
        total = values.sum(0)
        cv = [len(encode_signs(put,g,s,probabilities(*(total-row))))
              for row,(g,s) in zip(values,cases)]
        results.append(dict(rule=rule,prob=probabilities(*total).tolist(),cv=cv,
                            count=total[0].tolist(),correct=total[1].tolist()))
    best = min(range(2,len(results)),key=lambda i:(sum(results[i]["cv"]),results[i]["rule"]))
    return results,best
