"""Empirical synthesis on exact dyadic donor measurements. No free-algebra claim."""
from pathlib import Path
import operator
import sys
import numpy as np
from san.hasa.urhasa import Language, Op
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.abstract import Code, Program
from san.hasa.urhasa.terms import extend, evaluate
from san.hasa.edge_program import read_program
from benchmarks.weighted_translation.study import dispatch, probes
from benchmarks.weighted_translation.return_code.run import DONORS, get_models, PREVIOUS
from benchmarks.recipient_transfer.prepare import blocks, store
from benchmarks.residual_transfer.study import compare


OPS = Language("arithmetic",(Op("P",1,lambda a:np.maximum(0,a) if isinstance(a,np.ndarray)
                               else max(0,a)),Op("+",2,operator.add),Op("-",2,operator.sub)))
SCHEMA = Language("corrections",(Op("first",2,lambda *_:None),Op("next",3,lambda *_:None)))
CODE = Code(OPS)
BUDGET = 10000


def apply(program,i,*args):
    return evaluate(program.rules[i],args,extend(OPS,program.definitions))


def unpack(bits):
    return CODE.decode(bits,SCHEMA,OPS)


def exact(a):
    # Float32 is an integer multiple of 2**(-149). Keep Python integer arithmetic.
    return np.frompyfunc(lambda x:int(float(x)*2**149),1,1)(a)


def examples(net, x, index):
    left = x.copy().reshape(-1,8,8)
    left[:,:,4:] = 0
    left = left.reshape(-1,64)
    h = np.stack((0*x,left,x-left,x)).astype(object)
    den = int(net.divisor)
    for i in range(index+1):
        w = exact(net.weights[i])
        b = exact(net.biases[i])
        z = h@w+den*b
        h = np.maximum(z,0)
        den *= 2**149
    q = z[1]+z[2]-z[0]
    a = h[1]+h[2]-h[0]
    r,d = z[3]-q,h[3]-a
    if not index and np.any(r):
        raise ArithmeticError("first layer inherited an interaction")
    fields = [q,a,r,d] if index else [q,a,d]
    # Eight full-unit traces per image, spread across the width.
    return np.stack([v[:,::v.shape[1]//8] for v in fields],axis=-1).reshape(-1,len(fields))


def find(data,ops,depth,controls=False):
    vals = tuple(map(tuple,data[:,:-1].tolist()))
    goal = tuple(data[:,-1])
    null = []
    if controls:
        # Permute the image blocks together over units and donors.
        bank = data[:,-1].reshape(len(DONORS),8,-1)
        for k in range(40101,40200):
            order = np.random.default_rng(k).permutation(8)
            null.append(tuple(bank[:,order].ravel()))
    answers,n,stop = _search(len(vals[0]),vals,[goal]+null,ops,depth,BUDGET)
    return dict(term=answers.get(goal),depth=depth,tries=n,capped=stop,
                shuffled=[k+40101 for k,y in enumerate(null) if y in answers])


def cycle(model):
    samples = probes(model)
    g,i = dispatch(model,(1,16),samples)
    if not i["gate"]["accepted"] or read_program(g).math_bits:
        raise ArithmeticError("graph translation")
    return g,i


def reverse(g,model):
    m,i = dispatch(g,(16,1),probes(model))
    p = read_program(m)
    if not i["gate"]["accepted"] or p.graph_bits:
        raise ArithmeticError("math translation")
    compare(model,p.dense())
    return p.dense(),i


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    nets = get_models(PREVIOUS,0)
    x = blocks()[0]["donor_train"][0][:8]
    graphs,trace = {},{}
    one,two = [],[]
    for k in DONORS:
        graphs[k],a = cycle(nets[k])
        trace[k] = [a]
        one.append(examples(read_program(graphs[k]).dense(),x,0))
    first = np.vstack(one)
    local = find(first,OPS.ops,2)
    if local["term"] is None:
        raise RuntimeError("local fit missing")
    frozen = CODE.encode(Program((local["term"],),(("@0",0,1),None)),SCHEMA)
    (out/"local.txt").write_text(frozen+"\n")
    for k in DONORS:
        net,i = reverse(graphs[k],nets[k])
        trace[k].append(i)
        two.append(examples(net,x,1))
    later = np.vstack(two)
    restored = unpack((out/"local.txt").read_text().strip())
    ops = extend(OPS,restored.definitions)
    warm = (ops["@0"],*OPS.ops)
    fits = dict(first=local,cold2=find(later,OPS.ops,2),
                cold3=find(later,OPS.ops,3),warm=find(later,warm,2),
                null1=find(first,OPS.ops,2,True),null2=find(later,warm,2,True))
    if fits["warm"]["term"] is None:
        raise RuntimeError("deep fit missing")
    program = Program(restored.definitions,(restored.rules[0],fits["warm"]["term"]))
    bits = CODE.encode(program,SCHEMA)
    assert unpack(bits)==program
    for j,stage in enumerate([first,later]):
        for row in stage:
            if apply(unpack(bits),j,*row[:-1])!=row[-1]:
                raise AssertionError("writer replay")
    (out/"writer.txt").write_text(bits+"\n")
    store(out/"observations.json.gz",dict(first=first.tolist(),later=later.tolist()))
    store(out/"fit.json",dict(fits=fits,trace=trace,local=frozen,writer=bits))
    print(fits,program,bits,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
