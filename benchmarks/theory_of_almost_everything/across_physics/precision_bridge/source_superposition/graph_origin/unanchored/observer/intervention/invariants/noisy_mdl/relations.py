"""Conditional MDL on outcomes, never on a rescalable conservation residual."""
import numpy as np
from san.hasa.urhasa.empirical import EmpiricalUrHASA as Search, lengths, signed, unpack
from data import STEP

P = 20
WIDTH = 10


def fields(data):
    x,y,ij,_ = data
    i,j = ij.T
    k = np.arange(len(x))
    return i,j,k,x[k,i],x[k,j],y[k,i],y[k,j]


def pack(w):
    return "".join(str(int(z!=0)) for z in w)+"".join(signed(z,P) for z in w if z!=0)


def parse(packet):
    present = np.array([b=="1" for b in packet[:WIDTH]])
    raw = unpack(packet[WIDTH:],P)
    if len(present)!=WIDTH or present.sum()!=len(raw):
        raise ValueError("bad support or coefficient count")
    w = np.zeros(WIDTH)
    w[present] = raw
    return w


def inverse(w,x,i,j,delta):
    # Solve F(after)=F(before) for the last vector. For the full joint basis
    # its coefficient matrix has the form s I + [h]_x. No diagonality assumed.
    coeff = np.zeros((len(w),4,4))
    a,b = np.triu_indices(4,1)
    coeff[:,a,b] = w[:,4:]
    coeff -= coeff.transpose(0,2,1).copy()
    # h_i = sum_k c_ki x_k prior to changing i, and h_j after changing i.
    h = (coeff.transpose(0,2,1)@x.transpose(1,0,2).reshape(4,-1)).reshape(len(w),4,len(x),3)
    k = np.arange(len(x))
    rhs = -w[:,i,None]*delta-np.cross(h[:,i,k],delta)
    hj = h[:,j,k]+coeff[:,i,j,None]*delta
    s = w[:,j,None]
    valid = abs(s)>1.e-8
    safe = np.where(valid,s,1.)
    dv = (safe*rhs-np.cross(hj,rhs)+hj*np.sum(hj*rhs,axis=2,keepdims=True)/safe)
    dv /= safe**2+np.sum(hj**2,axis=2,keepdims=True)
    return x[k,j]+np.where(valid,dv,0.)


def roots(w,x,i,j,delta,linear):
    # Additional conditional code. Given the first two measured components of
    # exit i, substitute the learned affine vector law at j into the independently
    # proposed quadratic. Encode coordinate z with a root bit and a residual.
    n = len(i)
    k = np.arange(n)
    h = np.zeros((n,4))
    h[k,i] = 1.
    h[k,j] = -linear[i]/linear[j]
    d = delta[:,:2]
    z = x[:,:,2]
    u = x[:,:,:2]@d[:,:,None]
    p = (u[:,:,0]*2+h*np.sum(d*d,axis=1,keepdims=True))
    a,b = np.triu_indices(4)
    def dot(left,right):
        return w@(.5*(left[:,a]*right[:,b]+left[:,b]*right[:,a])).T
    A,B,C = dot(h,h),2*dot(z,h),dot(h,p)
    valid = abs(A)>1.e-7
    origin = np.where(valid,-B/(2*np.where(valid,A,1.)),0.)
    radius = np.sqrt(np.maximum(origin**2-C/np.where(valid,A,1.),0.))
    radius = np.where(valid,radius,0.)
    return x[k,i,2]+origin-radius,x[k,i,2]+origin+radius


def candidates(train,select,kind,linear=None):
    i,j,_,a,b,u,v = fields(select)
    scalar = kind=="scalar"
    target,copy = (u[:,2],a[:,2]) if scalar else (v,b)
    entries = []
    # All records pay two family bits. Other model lengths include their masks.
    for name,pred in (("zero",np.zeros_like(copy)),("copy",copy)):
        cost,k = lengths(pred[None],target,STEP)
        entries.append((name,"",2,int(cost[0]),int(k[0])))
    if scalar and linear is None:
        return entries
    for batch in Search.relations(*train[:2],kind,P):
        for start in range(0,len(batch),64):
            w = batch[start:start+64]
            if scalar:
                lo,hi = roots(w,select[0],i,j,u-a,linear)
                pred = np.where(abs(lo-target)<abs(hi-target),lo,hi)
            else:
                pred = inverse(w,select[0],i,j,u-a)
            cost,k = lengths(pred,target,STEP)
            cost += len(target) if scalar else 0
            for row,nb,width in zip(w,cost,k):
                code = pack(row)
                entries.append(("rule",code,2+len(code),int(nb),int(width)))
    return entries


def choose(entries,kind,price=1):
    def description(e):
        name,packet,model,data,k = e
        return dict(family=name,packet=packet,model=model,data=data,k=k,
                    weights=parse(packet).tolist() if packet else None)
    def bits(e):
        return price*e[2]+e[3]
    best = min(entries,key=bits)
    result = description(best)
    result["net"] = min(map(bits,entries[:2]))-bits(best)
    result["count"] = len(entries)
    # Diagnostics only. Additivity is classified after scoring.
    groups = {}
    for e in entries[2:]:
        mask = e[1][:WIDTH]
        cross = range(4,10) if kind=="vector" else (1,2,3,5,6,8)
        label = "joint" if any(mask[j]=="1" for j in cross) else "separable"
        if label not in groups or bits(e)<bits(groups[label]):
            groups[label] = e
    result["alternatives"] = {k:description(e) for k,e in groups.items()}
    return result


def affine(solution):
    if solution["family"]!="rule":
        return None
    w = parse(solution["packet"])
    if np.any(w[4:]) or np.min(abs(w[:4]))<1e-8:
        return None
    return w[:4]


def decode_prediction(solution,data):
    i,j,_,a,b,u,_ = fields(data)
    if solution["family"]!="rule":
        return np.zeros_like(b) if solution["family"]=="zero" else b
    return inverse(parse(solution["packet"])[None],data[0],i,j,u-a)[0]
