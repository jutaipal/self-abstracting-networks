"""Reversible abstraction of fitted arithmetic trees. No target vocabulary here.

Nodes are tuples with the opcode first. x and c are variables and small integers.
Abstracted tree definitions may contain numbered variable and coefficient holes.
"""
from collections import Counter
from itertools import combinations_with_replacement
import numpy as np


def design(x):
    """Linear combinations of atoms, every pair product and thresholded variables."""
    v = [("x", i) for i in range(x.shape[1])]
    pairs = list(combinations_with_replacement(range(len(v)), 2))
    # Order from small to large subtrees after grouping constant and step terms.
    terms = [("c", 1)] + [("step", t) for t in v] + v + [
        ("mul", v[i], v[j]) for i, j in pairs]
    a = np.column_stack([np.ones(len(x)), x >= 0, x,
                         np.stack([x[:, i]*x[:, j] for i, j in pairs], axis=1)])
    return terms, a


def build(terms, coef):
    tree = None
    for t, c in zip(terms, coef, strict=True):
        if not c:
            continue
        if t == ("c", 1):
            term = ("c", int(c))
        else:
            term = t if c == 1 else ("mul", ("c", int(c)), t)
        tree = term if tree is None else ("add", tree, term)
    return tree or ("c", 0)


def solve(x, y):
    """Try identity and nonnegative root links. Accept exact small-integer fits only."""
    terms, a = design(x)
    if np.linalg.matrix_rank(a) < len(terms):
        raise ValueError("underdetermined features")
    models = [None]*y.shape[1]
    for link, rhs in [(False, y), (True, y*y)]:
        weights = np.rint(np.linalg.lstsq(a, rhs, rcond=None)[0])
        ok = (np.abs(weights) <= 127).all(0)
        ok &= (np.abs(a @ weights - rhs) < 1e-8).all(0)
        if link:
            ok &= (y >= 0).all(0)
        for i in np.flatnonzero(ok):
            if models[i] is None:
                t = build(terms, weights[:, i])
                models[i] = ("root", t) if link else t
    return models


def nodes(t):
    yield t
    if t[0] not in ("x", "c", "xarg", "carg"):
        for child in t[1:]:
            yield from nodes(child)


def pattern(t, varying):
    args = []
    def walk(u):
        if u[0]=="x" or (varying and u[0]=="c"):
            if u not in args:
                args.append(u)
            return (u[0]+"arg", args.index(u))
        if u[0]=="c":
            return u
        return (u[0], *(walk(v) for v in u[1:]))
    return walk(t), tuple(args)


def size(t):
    """One-byte op/variable/hole. Literals also carry a signed byte."""
    return sum(1+(node[0]=="c") for node in nodes(t))


def pool(trees):
    """Choose useful definitions, allowing the same subtree to have multiple parses."""
    support = Counter()
    for tree in trees:
        for t in nodes(tree):
            if t[0] not in ("x", "c", "xarg", "carg"):
                support.update(dict.fromkeys((pattern(t, v)[0] for v in (False, True)), 1))
    candidates = [p for p, n in support.items() if n>=2]

    def choices(tree):
        for v in (False, True):
            body, args = pattern(tree, v)
            yield body, args

    def best(tree, lib):
        # Flat call with one raw byte per distinct argument. Its type is in the body.
        if tree[0] in ("x", "c"):
            return size(tree), tree
        children = [best(t, lib) for t in tree[1:]]
        value = 1+sum(c[0] for c in children)
        result = (tree[0], *(c[1] for c in children))
        for body, args in choices(tree):
            if body in lib and 1+len(args) < value:
                value, result = 1+len(args), ("call", lib.index(body), args)
        return value, result

    def pack(lib):
        out = [best(t, lib) for t in trees]
        total = 1+sum(size(p) for p in lib)+sum(c[0] for c in out)
        return total, [c[1] for c in out]

    lib = []
    total, packed = pack(lib)
    while len(lib)<64:
        options = [(pack(lib+[p]), p) for p in candidates if p not in lib]
        if not options:
            break
        (cost, updates), choice = min(options, key=lambda item: item[0][0])
        if cost >= total:
            break
        total, packed = cost, updates
        lib.append(choice)
    return lib, packed, total, candidates


def inline(t, lib, args=()):
    if t[0] == "call":
        return inline(lib[t[1]], lib, t[2])
    if t[0] in ("xarg", "carg"):
        return args[t[1]]
    if t[0] in ("x", "c"):
        return t
    return (t[0], *(inline(child, lib, args) for child in t[1:]))


def evaluate(t, x):
    if t[0]=="x":
        return x[:, t[1]]
    if t[0]=="c":
        return t[1]
    a = evaluate(t[1], x)
    if t[0]=="step":
        return (a>=0).astype(float)
    if t[0]=="root":
        return np.sqrt(a)
    b = evaluate(t[2], x)
    if t[0]=="add":
        return a+b
    if t[0]=="mul":
        return a*b
    raise ValueError(t[0])
