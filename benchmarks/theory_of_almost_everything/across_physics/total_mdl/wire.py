"""Conditional wire format. Decoding never reads any observed y or director."""
from pathlib import Path
import struct
import sys
import numpy as np
from language import inputs,dictionary,ATOMS
from edges import decode
from collect import ROMAN,ATOMIC

BASE=Path(__file__).resolve().parent.parent
DESIGN=(BASE/"expansion/results/design.bin").read_bytes()
SCOPE=("all","spectra","gravity","nonSpectra","developmentFree","joint")
FLEX=("@flex","orb0","orb1","orb2","orb3")
GRAVITY={"SPARC","Pantheon","Planck","Eclipsing","ProperMotion"}
TRAIN=set(("H","Li","Na","K","Be","Bennett5","Chwirut1","Nelson","Misra1a","Roszman1"))
ION2={"Be","Mg","Ca","Sr","Ba"}
PARAM={"R":109737., "r0":.0112, "m0":1.433,"v0":1.3271244e20/6.957e8/299792458./1000,
       "disk":.5, "bulge":.7, "period":11.}
VAL={k:float(np.float32(v)) for k,v in PARAM.items()}


def atom(name):
    return name in ATOMS or "_" in name


def kind(name):
    return "H" if atom(name) else name


def applies(name,scope):
    return {"all":True,"spectra":atom(name),"gravity":name in GRAVITY,
            "nonSpectra":not atom(name),"developmentFree":name not in TRAIN,"joint":(atom(name) or name in GRAVITY)}[scope]


def features(name,x):
    a,g,h,keys=dictionary(kind(name),x)
    # Node numbers name supplied graph coordinates, with a distinct graph type.
    family="state" if atom(name) else "landmark"
    keys=[family+k[4:] if k.startswith("node") else k for k in keys]
    if name=="SPARC":
        r,gas,disk,bulge=x[:,:4].T
        w=gas*abs(gas)+VAL["disk"]*disk*abs(disk)+VAL["bulge"]*bulge*abs(bulge)
        for key,u in [("baryonic speed",np.sqrt(w.clip(min=0))),
                      ("fourth root",(r*w).clip(min=0)**.25)]:
            a[:,keys.index(key)]=u/max(1.e-20,max(abs(u)))
    return a,g,h,keys


def vocab(items):
    # All entries determined from public design, independent of fitted labels.
    v={"@ryd","@mass","@velocity","orb0","orb1","orb2","orb3"}
    for k,x in items:
        v.update(features(k,x)[3])
    return sorted(v)+["@flex"]


def extras(key):
    if key in ("@ryd","@flex"): return ("R",)
    if key=="@mass": return ("r0","m0")
    if key=="@velocity": return ("r0","m0","v0")
    if key in ("baryonic speed","fourth root"): return ("disk","bulge")
    if key in ("cos11","sin11"): return ("period",)
    return ()


def baseline(name,x):
    if atom(name):
        q=ROMAN.index(name.split("_")[1])+1 if "_" in name else 1+(name in ION2)
        def phi(level):
            n,l,j=level.T
            return VAL["R"]*np.column_stack([q*q/n**2,
                q*np.eye(4)[np.minimum(3,l.astype(int))]/n[:,None]**3])
        return "@ryd",phi(x[:,:3])-phi(x[:,3:])
    if name in ("Eclipsing","ProperMotion"):
        r=x[:,0]
        z=(r/VAL["r0"])**2
        m=VAL["m0"]*(2/(z+np.sqrt(z*z+4)))**1.5
        red=name=="ProperMotion"
        return ("@velocity" if red else "@mass"),(m*VAL["v0"]/r if red else m)[:,None]
    raise ValueError(name)


def evaluate(name,x,f,program,w):
    if not program: return np.zeros(len(x))
    if program[0].startswith("@"):
        head,b=baseline(name,x)
        if program!=(head,)+tuple("orb"+str(i) for i in range(len(w))):
            raise ValueError(program)
        return b[:,0]+b[:,1:1+len(w)]@w
    a,g,h,keys=f
    out=np.zeros(len(x))
    for item,v in zip(program,w,strict=True):
        out+=a[:,keys.index(item)]*float(v)
    return out


def varint(v):
    if v<0: raise ValueError(v)
    w=bytearray()
    while v>=128:
        w.append((v&127)+128)
        v>>=7
    return bytes(w)+bytes([v])


def program_bytes(program,ids,wide):
    return varint(len(program))+b"".join(struct.pack("<I" if wide else "<H",ids[i]) for i in program)


def constants(progs):
    keys=sorted({k for p in progs for term in p for k in extras(term)})
    return b"".join(struct.pack("<f",VAL[k]) for k in keys)


def unpack(payload,design=DESIGN):
    pos=0
    def take(n):
        nonlocal pos
        if pos+n>len(payload): raise ValueError("short")
        data=payload[pos:pos+n];pos+=n
        return data
    def number():
        value=0
        for j in range(10):
            v=take(1)[0]
            value|=(v&127)<<(7*j)
            if v<128:return value
        raise ValueError("varint too long")
    items=list(inputs(design))
    symbols=vocab(items)
    mode,count=take(2)
    flex,mode=divmod(mode,16)
    if flex>2:raise ValueError(flex)
    wide,index=divmod(mode,8)
    if wide>1: raise ValueError(mode)
    scope=SCOPE[index]
    terms=[()]
    for i in range(count):
        line=tuple(symbols[int.from_bytes(take(4 if wide else 2),"little")] for _ in range(number()))
        if not line or line in terms: raise ValueError(line)
        terms.append(line)
    fixed=constants(terms)
    if take(len(fixed))!=fixed: raise ValueError("wrong shared constants")
    used=set()
    for k,x in items:
        if not applies(k,scope): continue
        p=take(1)[0]
        degree=None
        if flex==1 and p>=128:
            degree=p-128
            p=terms.index(FLEX)
        if p:used.add(p)
        program=terms[p]
        if program==FLEX:
            if flex==2:degree=take(1)[0]
            if degree is None or degree>4:raise ValueError(degree)
            program=("@ryd",)+FLEX[1:1+degree]
        length,step,flag=struct.unpack("<IdB",take(13))
        n=len(program)-int(bool(program) and program[0].startswith("@"))
        dtype="<f2" if flag&128 else "<f4"
        w=np.frombuffer(take(n*np.dtype(dtype).itemsize),dtype=dtype).astype(float)
        b=evaluate(k,x,features(k,x),program,w)
        residual=struct.pack("<IdBB",length+10,step,0,flag&127)+take(length)
        yield k,b+decode(kind(k),x,residual)
    if pos!=len(payload) or used!=set(range(1,count+1)):
        raise ValueError("trailing data or unused program")


if __name__=="__main__":
    print("task\tindex\tvalue")
    for k,y in unpack(Path(sys.argv[1]).read_bytes()):
        for i,v in enumerate(y): print(k,i,v,sep="\t")
