"""Attribute the length of the group/action table to its contributors, without choosing a basis."""
from fractions import Fraction
from itertools import combinations
from math import comb
from idea_codec import Reader, gamma, num, subset, check


def indices(mask,n):
    return [i for i in range(n) if mask>>i & 1]


def sparse(k,n):
    return len(gamma(k+1))+(comb(n,k)-1).bit_length()


def column_masks(rows,n):
    cols=[0]*n
    for j,row in enumerate(rows):
        while row:
            b=row & -row
            cols[b.bit_length()-1]|=1<<j
            row^=b
    return cols


def shortest(rows,n):
    # Three selector bits common to the five enumerated modes. Dimensions
    # and vocabulary are held fixed over coalitions and paid once in the stream.
    g=len(rows)
    cols=column_masks(rows,n)
    dictionary=sorted(set(cols)-{0})
    d=len(dictionary)
    costs=[g*n,sparse(sum(x.bit_count() for x in rows),g*n),
           sum(sparse(x.bit_count(),n) for x in rows),sum(sparse(x.bit_count(),g) for x in cols),
           len(gamma(d+1))+sum(sparse(x.bit_count(),g) for x in dictionary)+n*d.bit_length()]
    mode=min(range(len(costs)),key=costs.__getitem__)
    return mode,costs[mode]+3


def encode_table(rows,n):
    g=len(rows)
    cols=column_masks(rows,n)
    dictionary=sorted(set(cols)-{0})
    mode,total=shortest(rows,n)
    def field(v,m):
        if not v:
            return gamma(1)
        ids=indices(v,m)
        rank=subset(ids,m,"subset")[len(gamma(len(ids))):]
        return gamma(len(ids)+1)+rank
    if mode==0:
        payload="".join(num(x,n) for x in rows)
    elif mode==1:
        payload=field(sum(x<<(j*n) for j,x in enumerate(rows)),n*g)
    elif mode==2:
        payload="".join(field(v,n) for v in rows)
    elif mode==3:
        payload="".join(field(v,g) for v in cols)
    else:
        d=len(dictionary)
        book=[0]+dictionary
        payload=gamma(d+1)+"".join(field(v,g) for v in dictionary)
        payload+="".join(num(book.index(v),d.bit_length()) for v in cols)
    bits=num(mode,3)+payload
    check(len(bits)==total,"coalition price mismatch")
    return bits


def decode_table(bits,n,g):
    r=Reader(b"")
    r.bits=bits
    mode=r.get(3)
    def field(m):
        k=r.positive()-1
        check(0<=k<=m,"coalition length")
        v=m-1
        rank=r.get((comb(m,k)-1).bit_length())
        check(rank<comb(m,k),"coalition rank")
        x=0
        for i in range(k,0,-1):
            while comb(v,i)>rank:
                v-=1
            x|=1<<v
            rank-=comb(v,i)
            v-=1
        return x
    if mode==0:
        rows=[r.get(n) for _ in range(g)]
    elif mode==1:
        v=field(n*g)
        rows=[(v>>(j*n))&((1<<n)-1) for j in range(g)]
    elif mode==2:
        rows=[field(n) for _ in range(g)]
    else:
        check(mode in (3,4),"mode")
        if mode==3:
            cols=[field(g) for _ in range(n)]
        else:
            d=r.positive()-1
            book=[0]+[field(g) for _ in range(d)]
            cols=[book[r.get(d.bit_length())] for _ in range(n)]
        rows=column_masks(cols,g)
    check(r.pos==len(bits),"unused bits")
    return rows


def shapley(views,scope,actor,confirm=False):
    names=sorted({actor[i] for i in views})
    q=len(names)
    tokens=sorted(set().union(*views.values()))
    n=len(tokens)
    by_name={a:[0]*len(scope) for a in names}
    for k,tags in views.items():
        bits=sum(1<<tokens.index(x) for x in tags)
        for j,pool in enumerate(scope.values()):
            if k in pool:
                by_name[actor[k]][j]|=bits
    sizes=[None]*(1<<q)
    matrices=[]
    modes=[]
    for s in range(1<<q):
        bit=s & -s
        rows=([a|b for a,b in zip(matrices[s^bit],by_name[names[bit.bit_length()-1]])]
              if s else [0]*len(scope))
        matrices.append(rows)
        mode,sizes[s]=shortest(rows,n)
        modes.append(mode)
        if confirm or s in (0,(1<<q)-1):
            code=encode_table(rows,n)
            check(decode_table(code,n,len(scope))==rows,"table replay")
    result={}
    total=sizes[-1]-sizes[0]
    for i,a in enumerate(names):
        marg=[(s.bit_count(),sizes[s|(1<<i)]-sizes[s]) for s in range(1<<q) if not s>>i&1]
        share=sum(Fraction(b,q*comb(q-1,k)) for k,b in marg)
        result[a]=dict(bits=float(share),exact=str(share),pct=100*float(share)/total,
                       alone=sizes[1<<i]-sizes[0],last=sizes[-1]-sizes[-1-(1<<i)],
                       negative_marginals=sum(b<0 for _,b in marg))
    check(sum(Fraction(y["exact"]) for y in result.values())==total,"Shapley additivity")
    return dict(order=names,conditional_bits=sizes,code_indices=modes,
                all_minus_empty=total,credit=result,full_stream=encode_table(matrices[-1],n))
