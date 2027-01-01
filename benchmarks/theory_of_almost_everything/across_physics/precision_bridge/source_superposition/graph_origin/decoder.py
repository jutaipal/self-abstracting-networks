"""Shared packet decoder. No learned law or model-specific search imports."""
from itertools import permutations
import numpy as np

PORTS = ("x","z","r","m","M","t",*(f"r{i}" for i in range(8)),"a","b")
OPS = ("add","sub","mul","inv","sq","sqrt","cos","sum")
ARITY = dict(zip(OPS,[2,2,2,1,1,1,1,1]))
VOC = PORTS+OPS+("ref",)
SIZES = {"P2":2,"P4":4,"P6":6,"P8":8}
FAMILY = ("math","graph","mixed")
GROUPS = ("separate","by_family","joint")


def partition(full,policy):
    pure = ("Q","force")+(("G","C") if full else ())
    loops = tuple(SIZES)
    if policy=="separate":
        return [(k,) for k in pure+loops]
    if policy=="by_family":
        return [(k,) for k in pure]+[loops]
    return [pure+loops]


def width(n):
    return (n-1).bit_length()


class Reader:
    def __init__(self,bits):
        self.s = bits
        self.i = 0

    def take(self,k):
        if k<0 or self.i+k>len(self.s):
            raise ValueError("truncated packet")
        self.i += k
        return int(self.s[self.i-k:self.i],2) if k else 0

    def gamma(self):
        k = 0
        while self.take(1)==0:
            k += 1
        return (1<<k)+self.take(k)

    def translation(self):
        return ("d",self.translation(),self.translation()) if self.take(1) else self.take(1)

    def expression(self,defs):
        if self.price==0:
            token = VOC[self.take(5)]
        elif self.take(1)==0:
            token = OPS[self.take(3)]
        else:
            token = "ref" if self.take(1) else PORTS[self.take(4)]
        if token=="ref":
            return defs[self.take(width(len(defs)))]
        if token in PORTS:
            return token
        return (token,*(self.expression(defs) for _ in range(ARITY[token])))

    def block(self,count):
        if self.method=="graph":
            terms = list(PORTS)
            for _ in range(self.gamma()-1):
                op = OPS[self.take(3)]
                args = [terms[self.take(width(len(terms)))] for _ in range(ARITY[op])]
                terms.append((op,*args))
            return [terms[self.take(width(len(terms)))] for _ in range(count)]
        defs = []
        if self.method=="mixed":
            for _ in range(self.gamma()-1):
                defs.append(self.expression(defs))
        return [self.expression(defs) for _ in range(count)]

    def read(self):
        self.price,full = self.take(1),self.take(1)
        self.method = FAMILY[self.take(2)]
        groups = partition(full,GROUPS[self.take(2)])
        indexed = self.take(1)
        dictionary = None
        if self.take(1):
            terms = [self.translation(),self.translation()]
            mapping = tuple(permutations(range(5)))[self.take(7)]
            dictionary = (terms,mapping)
        masks = {}
        if indexed:
            for key,n in SIZES.items():
                signs = [self.take(1) for _ in range(n)]
                if sum(signs)!=n//2:
                    raise ValueError("unbalanced assignments")
                masks[key] = signs
        models = {}
        for keys in groups:
            slots = list(dict.fromkeys("*" if k in masks else k for k in keys))
            terms = dict(zip(slots,self.block(len(slots))))
            for k in keys:
                models[k] = terms["*" if k in masks else k]
        if self.i!=len(self.s):
            raise ValueError("trailing bits")
        return models,masks,dictionary


def evaluate(term,inputs,mask=None):
    if isinstance(term,str):
        return inputs[term]
    op = term[0]
    if op=="sum":
        plus = [i for i,s in enumerate(mask) if s]
        minus = [i for i,s in enumerate(mask) if not s]
        return sum(evaluate(term[1],dict(inputs,a=inputs["r"+str(i)],b=inputs["r"+str(j)]))
                   for i,j in zip(plus,minus))
    args = [evaluate(t,inputs,mask) for t in term[1:]]
    return {"add":np.add,"sub":np.subtract,"mul":np.multiply,"cos":np.cos,
            "sqrt":np.sqrt,"inv":np.reciprocal,"sq":np.square}[op](*args)
