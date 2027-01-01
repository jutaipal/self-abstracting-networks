"""Lossless, self-delimiting archive examples. No timing measurements enter."""
from itertools import product

from terrain import STEPS, compile_cell, execute

MASK = {"F": "10", "B": "01", "FB": "11"}


def gamma(n):
    assert n > 0
    return "0" * (n.bit_length() - 1) + format(n, "b")


def encode(tasks, name, resident):
    bits = gamma(len(tasks))
    if name == "literal":
        # Different fixed decoder, reported separately. Add one selector bit
        # uniformly to allow both this format and dictionary coding.
        return bits + "".join(format(t, "02b") for t in tasks)
    if resident is None:
        bits += MASK[name]
    else:
        bits += "0" if resident == name else "1" + MASK[name]
    for task in tasks:
        word = compile_cell(name, task)
        for step in word:
            bits += "1"
            if name == "FB":
                bits += "0" if step == 1 else "1"
        bits += "0"
    return bits


def decode(bits, resident, literal):
    stream = iter(bits)
    width = 0
    while next(stream) == "0":
        width += 1
    n = int("1" + "".join(next(stream) for _ in range(width)), 2)
    if literal:
        out = [int(next(stream) + next(stream), 2) for _ in range(n)]
    else:
        if resident is not None and next(stream) == "0":
            name = resident
        else:
            mask = next(stream) + next(stream)
            name = {v: k for k, v in MASK.items()}[mask]
        out = []
        for _ in range(n):
            word = []
            while next(stream) == "1":
                word.append(STEPS[name][int(next(stream)) if name == "FB" else 0])
            out.append(execute(0, word))
    assert next(stream, None) is None
    return tuple(out)


def audit():
    cases = {}
    checked = 0
    for n in range(1, 5):
        for tasks in product(range(4), repeat=n):
            keep = tasks in ((1, 3, 2), (1, 1, 1, 3), (0, 0, 0, 0))
            if keep:
                cases[str(tasks)] = {}
            for resident in (None, *STEPS):
                for name in (*STEPS, "literal"):
                    bits = encode(tasks, name, resident)
                    assert tasks == decode(bits, resident, name == "literal")
                    checked += 1
                    if keep:
                        row = cases[str(tasks)].setdefault(resident or "common", {})
                        row[name] = {"bits": len(bits), "message": bits}
    return {"checked": checked, "cases": cases}
