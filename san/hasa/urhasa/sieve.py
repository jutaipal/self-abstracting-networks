"""Opt-in sieve for pure finite languages with fixed per-use token codes."""
from collections import defaultdict
from .terms import Language, Op, assignments


def sieve(language, costs):
    """Return reduced Language and direct removed-name -> retained-name witnesses.

    costs maps each operation to (bits, execution units). Ports stay fixed.
    Assumes unrestricted same-arity substitution and additive costs.
    """
    if language.size is None:
        raise ValueError("need complete finite semantics")
    groups = defaultdict(list)
    for op in language.ops:
        bits, work = costs[op.name]
        if any(type(x) is not int or x < 0 for x in (bits, work)):
            raise ValueError("expected natural costs")
        table = tuple(op.apply(*row) for row in assignments(language.size, op.arity))
        if any(type(x) is not int or not 0 <= x < language.size for x in table):
            raise ValueError("operation outside indexed carrier")
        groups[op.arity, table].append((bits, work, op.name))
    removed = {}
    for group in groups.values():
        fastest = None
        for bits, work, name in sorted(group):
            if fastest is None or work < fastest:
                fastest, witness = work, name
            else:
                removed[name] = witness
    return Language(language.name, tuple(op for op in language.ops
                                        if op.name not in removed), language.size), removed


def rewrite(term, removed):
    if isinstance(term, int):
        return term
    return (removed.get(term[0], term[0]), *(rewrite(t, removed) for t in term[1:]))


def binary_rules(dimension, max_bits=8):
    """Stream axial binary local rules in numeric order, refusing larger tables."""
    if type(dimension) is not int or not 0 <= dimension <= 3:
        raise ValueError("urHASA supports at most eight ports")
    arity = 2 * dimension + 1
    width = 1 << arity
    if width > max_bits:
        raise ValueError("rule width exceeds explicit enumeration limit")
    for code in range(1 << width):
        def apply(*args, rule=code):
            return (rule >> sum(x << i for i, x in enumerate(args))) & 1
        yield Op(f"d{dimension}r{code}", arity, apply)
