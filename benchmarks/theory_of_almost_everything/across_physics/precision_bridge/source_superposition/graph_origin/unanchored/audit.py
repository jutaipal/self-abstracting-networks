"""Check all decoded models on fresh geometry. Read historical targets only after selection."""
import csv
import gzip
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from decoder import SIZES
from read_model import decode,evaluate
from evidence import recover
from instrument import candidates
from simulate import OUT,save
from terrain import ports,layout,points,distances,observe

SEED = 75401


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path,"rt") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def bridge_check(data,payload):
    terms,index = payload
    mapping = tuple(permutations(range(5)))[index]
    def transform(expr,a,b):
        if isinstance(expr,int):
            return (a,b)[expr]
        return (transform(expr[1],a,b)-transform(expr[2],a,b))%5
    for symbol,(x,y),z in data["observations"]:
        a,b,c = [mapping[int(t[1:])] for t in (x,y,z)]
        assert transform(terms["jk".index(symbol)],a,b)==c


def checks(law):
    s,h = law
    rng = np.random.default_rng(SEED)
    # Independent counterfactuals. Check the original archive only for its own world.
    x,z = rng.uniform(-18,18,256),rng.uniform(.05,1,256)
    r = rng.uniform(.31,2.5,256)
    yield "Q",dict(x=x),(np.exp(1j*x)**h).real
    yield "G",dict(z=z),z**.5
    yield "C",dict(x=x,z=z),(np.exp(1j*x*z**.5)**h).real
    # Independent derivative via the imaginary part of an analytic continuation.
    yield "force",dict(r=r),-(s/(r+1.e-16j)).imag/1.e-16
    m,M,t = rng.uniform(.2,2,(3,256))
    a,b = rng.uniform(.4,2,(2,256))
    p = s*m*M*t
    yield "P2",dict(m=m,M=M,t=t,r0=a,r1=b),((np.exp(1j*p/a)*np.exp(-1j*p/b))**h).real
    _,ops = ports(75101)
    for n in (2,3,4):
        _,order,_ = layout(75101,n,ops)
        case = points(SEED+n,n,256,outer=True)
        coord = distances(*case[1:],order)
        # A complex product around the original directed loop, before scrambling.
        _,y = observe(SEED+n+5,case,order,"primary")
        features = dict(zip(("m","M","t"),case[0].T))
        features.update({"r"+str(i):v for i,v in enumerate(coord.T)})
        yield "P"+str(2*n),features,y
    r = rng.uniform(.9,1.4,256)
    k,u = rng.uniform(.05,.32,256),rng.uniform(-.18,.18,256)
    d,g = rng.uniform(.25,.6,256),rng.uniform(.5,1.5,256)*rng.choice((-1,1),256)
    hold,ref = rng.uniform(.3,9,256),rng.uniform(1,2,256)
    velocity = u+k*(s/(r+1.e-16j)).imag/1.e-16
    final = r+velocity*d*g
    assert final.min()>=.35
    first = np.exp(1j*s*hold/final)
    second = np.exp(1j*s*hold/ref)
    yield "D",dict(r=r,r0=u,r1=k,r2=d*g,r3=ref,t=hold),((first*second.conjugate())**h).real
    if law==(1.,1):
        old = rows("../../../out/signals.tsv.gz")
        for task in ("Q","G","C"):
            q = [e for e in old if e["role"]==task and e["block"] in ("test","far")]
            x,z,y = np.array([[float(e[k]) for k in ("x","z","y")] for e in q]).T
            yield task,dict(x=x,z=z),y
        q = [e for e in rows("../../out/calibration.tsv.gz") if e["part"]=="outer"]
        # Use just the old scalar observable. No imaginary quadrature in scoring.
        values = np.array([[float(e[k]) for k in ("m","M","time","r","s","real")] for e in q])
        yield "P2",dict(zip(("m","M","t","r0","r1"),values.T[:5])),values[:,5]


def bits(files):
    lengths = [Path(p).stat().st_size for p in files]
    return sum(lengths),sum(8*n+2*n.bit_length()-1 for n in lengths)


def main():
    if not __debug__:
        raise ValueError("run with assertions enabled")
    static = json.loads(Path("../out/invariants.json").read_text())["75101"]
    tests = [list(checks(law)) for law in candidates()]
    scores = rows(OUT/"scores.tsv")
    data = json.loads((OUT/"packets.json").read_text())
    alternate = rows(OUT/"dialects.tsv")
    assert len(data)==len(scores)==296 and len(alternate)==36
    compiled = [("0",r,data[r["key"]]) for r in scores]+[("1",r,r) for r in alternate]
    report = []
    for tag,row,packet in compiled:
        world, = recover(packet["transcript"])
        assert world==int(row["world"])
        bits_in = tag+packet["bits"]
        assert len(bits_in)==1+int(row["model_bits"])
        terms,masks,bridge = decode(bits_in)
        assert set(terms)=={"Q","G","C","force",*SIZES}|({"D"} if row.get("n","9")=="9" else set())
        bridge_check(static,bridge)
        worst = 0.
        n = 0
        for name,features,y in tests[world]:
            if name not in terms:
                continue
            pred = evaluate(terms[name],features,masks.get(name))
            err = float(np.max(np.abs(pred-y)))
            assert pred.shape==y.shape and err<1.e-9, (world,name,err)
            worst = max(worst,err)
            n += len(y)
        for invalid in (bits_in[:-1],bits_in+"0"):
            try:
                decode(invalid)
            except (ValueError,IndexError):
                continue
            raise AssertionError("accepted truncated or trailing bits")
        report.append(dict(world=world,seed=SEED,source="contexts" if tag=="1" else "tasks",
            key=row.get("key",str(row["groups"])),joint_bits=len(bits_in),
            n=n,max_error=worst,packet=bits_in))
    save("checked.tsv",report)
    print("Programs verified",len(report),"predictions including repeats",sum(t["n"] for t in report))
    print("Max absolute error",max(t["max_error"] for t in report))
    print("Every local translation checked against all 50 anonymous operations")
    print("Decoder bytes and bits with gamma length per file, given Python, NumPy and schema")
    common = ["../decoder.py","meta_reader.py","context_reader.py","read_model.py"]
    print("Both model codes",bits(common))
    base = Path(__import__("san.hasa.urhasa.experiment",fromlist=["experiment"]).__file__).parent
    overhead = ["instrument.py","candidates.tsv","evidence.py",base/"experiment.py"]
    print("Extra to decode the instrument transcript given urHASA",bits(overhead))
    overhead += [base/(x+".py") for x in ("__init__","abstract","discovery","terms","writer")]
    overhead += [base.parent/(x+".py") for x in
                  ("polynomial_codec","frame_consolidator","finitist_graph_mdl","math_graph_projector")]
    print("Extra including import dependencies in replay environment",bits(overhead))


if __name__=="__main__":
    main()
