"""Finite messages for a specified spelling of two actions and measured inputs."""
from pathlib import Path
from fractions import Fraction as F
from dataclasses import dataclass
import csv, math, zlib

ROOT = Path(__file__).resolve().parent
OUT = Path("out")
SOURCE = ROOT.parent/"total_mdl"/"theory"
MODES = ["SM", "GR", "split", "joined"]


@dataclass(frozen=True)
class Quantity:
    sector:str
    name:str
    value:F
    width:F
    units:str
    kind:str


def inputs(cosmology="Planck", rho=1, normalise=False):
    with (ROOT/"pdg.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    q=[]
    for r in rows:
        if r["sector"]=="aux":continue
        w=F(r["width"])
        if normalise and r["kind"]=="CL90":w/=F("1.6448536269514722")
        q.append(Quantity(r["sector"],r["name"],F(r["value"]),w,r["units"],r["kind"]))
    (h,dh),(om,dom)=[(F(r["value"]),F(r["width"])) for r in rows if r["source"]==cosmology]
    # Lambda = 3 H_0^2 Omega_Lambda / c^2. Mpc in metres.
    v=3*(h*100000/(F("3.0856775814913673e22")*299792458))**2*om
    a,b=2*dh/h,dom/om
    w=v*F(str(math.sqrt(a*a+b*b+2*rho*a*b)))
    q.append(Quantity("GR","Lambda",v,w,"m^-2","propagated"))
    assert sum(r.sector=="SM" for r in q)==19 and len(q)==21
    return q


def syntax():
    both=[]
    for name in ("split","joined"):
        buf=(SOURCE/(name+".bin")).read_bytes()
        assert len(buf)-4==int.from_bytes(buf[:4],"big")
        both.append(buf[4:])
    split,joined=both
    left,right=split.rsplit(b"|",1)
    assert left+b"+"+right==joined
    header=left[:left.index(b"quantum[")]
    return dict(SM=left,GR=header+right,split=split,joined=joined)


def field(k,n):
    assert 0<=k<1<<n
    return format(k,"0%db"%n) if n else ""


def gamma(k):
    assert k>0
    return "0"*(k.bit_length()-1)+bin(k)[2:]


def integer(e):
    return gamma(1+2*e if e>=0 else -2*e)


def mantissa(x,w,b):
    # Scientific notation in radix b. Use the first resolution whose
    # half-step <= w, even when the actual x happens to be near a short value.
    assert x>0 and w>0
    u=F(1)
    e=0
    while u>x:
        u/=b
        e-=1
    while u*b<=x:
        u*=b
        e+=1
    k=0
    while u>2*w:
        u/=b
        k+=1
    m=round(x/u)
    if m==b**(k+1):
        m//=b
        e+=1
    assert b**k<=m<b**(k+1)
    assert abs(x-F(b)**(e-k)*m)<=w
    return e,k,m


def number(r,b):
    if r.value==0:return "0"
    e,k,m=mantissa(abs(r.value),r.width,b)
    digits=((b-1)*b**k-1).bit_length()
    return "1"+str(int(r.value<0))+integer(e)+gamma(1+k)+field(m-b**k,digits)


def pack(mode,raw,qs,radix,compressed):
    if compressed:
        z=zlib.compressobj(9,wbits=-15)
        data=z.compress(raw)+z.flush()
        width=8
    else:
        data=raw
        width=7
    header=field(MODES.index(mode),2)+str(int(compressed))+str(int(radix==10))
    law=header+gamma(len(data))+"".join(field(v,width) for v in data)
    params="".join(number(r,radix) for r in qs)
    return law,params


def unpack(bits):
    # This decoder has no access to numerical inputs, tolerances, or action text.
    pos=0
    def take(n):
        nonlocal pos
        if pos+n>len(bits):raise ValueError("truncated message")
        z=bits[pos:pos+n]
        pos+=n
        return int(z,2) if n else 0
    def natural():
        n=0
        while take(1)==0:n+=1
        return (1<<n)+take(n)
    mode=MODES[take(2)]
    compressed=take(1)
    b=10 if take(1) else 2
    raw=bytes(take(8 if compressed else 7) for _ in range(natural()))
    if compressed:raw=zlib.decompress(raw,wbits=-15)
    vals=[]
    nparam=dict(SM=19,GR=2,split=21,joined=21)[mode]
    if b"nuR(" in raw:nparam+=6
    for _ in range(nparam):
        if take(1)==0:
            vals.append(F(0))
            continue
        sign=(-1)**take(1)
        u=natural()
        e=(u-1)//2 if u%2 else -(u//2)
        k=natural()-1
        n=(b-1)*b**k
        m=take((n-1).bit_length())
        if m>=n:raise ValueError("noncanonical significand")
        vals.append(sign*F(b)**(e-k)*(m+b**k))
    assert pos==len(bits)
    return mode,raw,vals


def table(file,rows):
    with (OUT/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n",delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def info(r,tau=1.):
    # Illustrative diagonal log-precision component, conditional on scale.
    if r.value==0:return 0.
    return .5*math.log2(1+(tau*float(r.value/r.width))**2)


def run():
    OUT.mkdir(exist_ok=True)
    rows,values,precision=[],[],[]
    for cosmo,rho,norm in [("Planck",1,False),("Planck",0,False),("Planck",-1,False),
                           ("P-ACT-LB2",1,False),("Planck",1,True)]:
        tag=f"{cosmo}_{rho}_{int(norm)}"
        main=tag=="Planck_1_0"
        q=inputs(cosmo,rho,norm)
        for mode,raw in syntax().items():
            qs=[r for r in q if r.sector==mode or mode in ("joined","split")]
            costs=[]
            for radix in (2,10):
                for compressed in (False,True):
                    l,p=pack(mode,raw,qs,radix,compressed)
                    bits=l+p
                    m,s,v=unpack(bits)
                    assert m==mode and s==raw and len(v)==len(qs)
                    assert all(abs(a-r.value)<=r.width for r,a in zip(qs,v,strict=True))
                    costs.append((len(bits),bits,radix,v,len(l)))
                    rows.append(dict(scenario=tag,sector=mode,radix=radix,deflate=int(compressed),
                        structure=len(l),parameters=len(p),total=len(bits)))
            best,bits,base,v,size=min(costs)
            if main:
                # The printable bit string and newline are a transport envelope.
                (OUT/(mode+".bits")).write_text(bits+"\n")
                print(mode,base,"law",size,"params",best-size,"total",best)
                if mode in ("SM","GR"):
                    for r,a in zip(qs,v,strict=True):
                        values.append(dict(sector=mode,name=r.name,units=r.units,value=float(r.value),
                            width=float(r.width),kind=r.kind,decoded=float(a),error_in_widths=float(abs(a-r.value)/r.width),
                            radix=base,bits=len(number(r,base)),scale_information=info(r)))
            for tau in (.1,1.,10.):
                precision.append(dict(scenario=tag,sector=mode,tau=tau,
                    info_bits=sum(info(r,tau) for r in qs),min_bits=best,law=size,parameters=best-size))
    table("parameter_costs.tsv",values)
    table("formats.tsv",rows)
    table("precision.tsv",precision)
    print("Scale information",[(p["sector"],p["info_bits"]) for p in precision if p["scenario"]=="Planck_1_0" and p["tau"]==1])
    print("Uniform strong CP constraint, bits",math.log2(math.pi/1e-10))


if __name__=="__main__":run()
