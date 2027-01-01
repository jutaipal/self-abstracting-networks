"""Constructive examples. Only the flat arithmetic nodes go to the writer."""
from random import Random

from san.hasa import FiniteMathGraph, FiniteRational, GraphOpNode


def example(seed, case):
    rng = Random(seed)
    nodes = []

    def put(op, *xs, c=None, var=None):
        i = len(nodes)
        rat = FiniteRational(c, 1) if c is not None else None
        nodes.append(GraphOpNode(i, op, xs, coeff=rat, var_idx=var))
        return i

    def add(a, b):
        return put("add", a, b)

    def mul(a, b):
        return put("mul", a, b)

    xs = [put("var", var=i) for i in rng.sample(range(6), 6)]
    factors = rng.sample(range(2, 40), 20)
    index = 0

    def small(a, b):
        nonlocal index
        k = index if case == "changed" else 0
        index += 2
        t = add(mul(a, b), mul(a, a))
        return add(add(t, put("scale", b, c=factors[k])), put("const", c=factors[k+1]))

    def large(a, b):
        v = small(a, b)
        return add(small(v, add(a, b)), small(b, v))

    if case == "none":
        root = add(mul(xs[0], xs[1]), xs[2])
    elif case == "flat":
        root = add(add(small(*xs[:2]), small(*xs[2:4])), small(*xs[4:]))
    elif case in ("nested", "changed"):
        root = add(add(large(*xs[:2]), large(*xs[2:4])),
                   add(large(*xs[4:]), small(xs[0], xs[4])))
    else:
        raise ValueError(case)
    return FiniteMathGraph("operator_dag", "polynomial", 6, 0., 0., 0., 0., 2,
                           nodes=nodes, root_id=root)
