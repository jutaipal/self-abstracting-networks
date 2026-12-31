"""A small typed search space. Public observations never contain task identities."""
import ctypes as C
from collections import Counter
from dataclasses import dataclass
import itertools
import numpy as np
from context import HERE, Expr, GranularLibrary, GranularMacro, evaluate_expr, GraphBatch, GraphInstance

CAP = 4200
DEPTH = 8
MODES = (False, True)


class Row(C.Structure):
    _fields_ = [("initial", C.c_uint64), ("mask", C.c_uint64*3),
                ("neighbors", C.c_uint64*64), ("weight", C.c_double*64), ("label", C.c_double)]


native = C.CDLL(str(HERE/"scan.so"))
native.scan.argtypes = [C.POINTER(Row), C.c_int, C.c_void_p, C.c_int, C.c_int,
                        C.c_int, C.POINTER(C.c_int)]
native.predict.argtypes = [C.POINTER(Row), C.c_int, C.c_char_p, C.c_int, C.c_void_p]


def pack(graphs, labels=None):
    data = (Row*len(graphs))()
    for i, (row, g) in enumerate(zip(data, graphs)):
        assert 0 <= g.seed < g.n_nodes <= 63 and g.undirected
        row.initial = 1 << int(g.seed)
        for v in range(g.n_nodes):
            c = int(g.node_states[v])
            if c in (1, 2, 3):
                row.mask[c-1] |= 1 << v
            row.weight[v] = g.node_feats[v, 0]
        for a, b in g.edges:
            row.neighbors[a] |= 1 << int(b)
            row.neighbors[b] |= 1 << int(a)
        if labels is not None:
            row.label = labels[i]
    return data


def legal(w):
    return (0 < len(w) <= DEPTH and w.startswith("n") and set(w) <= set("nabc")
            and all(a == "n" or b == "n" for a, b in zip(w, w[1:])))


def words(prefix="n"):
    yield prefix
    if len(prefix) < DEPTH:
        for atom in ("nabc" if prefix.endswith("n") else "n"):
            yield from words(prefix+atom)


def pattern(w):
    return "".join("n" if op == "n" else "?" for op in w)


def induce(solutions, parent=()):
    """Bottom-up pair substitution on confirmed programs, with colour arguments.
    The input is the fitted words, never oracle code. M1 and M2 keep their bodies.
    """
    corpus = [parse(w, parent) for w in solutions]
    counts = Counter((a, b) for path in corpus for a, b in zip(path, path[1:]))
    choices = [(v, k) for k, v in counts.items() if v >= 2 and k not in parent]
    return parent + (max(choices)[1],) if choices else parent


def expansions(lib):
    d = {"n": "n", "?": "?"}
    for i, (a, b) in enumerate(lib):
        d[str(i)] = d[a] + d[b]
    return d


def parse(w, lib):
    """Shortest parse with fallback to any atomic expansion, no irreversible merge."""
    d = expansions(lib)
    p = pattern(w)
    best = [()]
    for end in range(1, len(p)+1):
        best.append(min((best[end-len(piece)] + (name,) for name, piece in d.items()
                         if p[:end].endswith(piece)), key=lambda z: (len(z), z)))
    return best[-1]


def render(w, lib):
    d = expansions(lib)
    tokens = parse(w, lib)
    assert "".join(d[t] for t in tokens) == pattern(w)
    args = "".join(c for c in w if c != "n")
    return "".join(tokens) + ":" + args


def unpack(script, lib):
    tokens, args = script.split(":")
    d = expansions(lib)
    p = "".join(d[t] for t in tokens)
    assert p.count("?") == len(args)
    a = iter(args)
    w = "".join(next(a) if t == "?" else t for t in p)
    assert legal(w)
    return w


def graph(script, repeat, lib):
    """Compile a script to executable SAN expressions including nested macro calls."""
    d = expansions(lib)
    out = GranularLibrary()
    slot = lambda k: Expr("slot", (), k)
    def build(tokens, x, args):
        j = 0
        for t in tokens:
            n = d[t].count("?")
            if t == "n":
                x = Expr("nbr_any", (x,))
            elif t == "?":
                x = Expr("mul", (x, args[j]))
            else:
                x = Expr("macro_call", (x, *args[j:j+n]), "M"+t)
            j += n
        assert j == len(args)
        return x
    for i, body in enumerate(lib):
        full = d[str(i)]
        k = full.count("?")
        expr = build(body, slot(0), tuple(slot(j+1) for j in range(k)))
        out.macros["M"+str(i)] = GranularMacro("M"+str(i), expr, k+1, len(full), full.count("n"))
    tokens, args = script.split(":")
    masks = tuple(Expr("eq_state", (), ord(c)-96) for c in args)
    seed = Expr("seed")
    if repeat:
        body = Expr("or", (slot(0), build(tokens, slot(0), masks)))
        word = unpack(script, lib)
        out.macros["R"] = GranularMacro("R", body, 1, 1+len(word), word.count("n"),
                                         is_endomorphism=True)
        reached = Expr("fixpoint", (seed,), "R")
    else:
        reached = Expr("or", (seed, build(tokens, seed, masks)))
    root = Expr("sum", (Expr("mul", (reached, Expr("node_feat", (), 0))),))
    return root, out


def evaluate(script, repeat, lib, batch):
    root, macros = graph(script, repeat, lib)
    return evaluate_expr(root, batch, lib=macros)


def predict(data, w, repeat):
    assert legal(w)
    result = np.empty(len(data), dtype=np.float64)
    cost = native.predict(data, len(data), w.encode(), repeat, result.ctypes.data)
    assert cost >= 0 and np.isfinite(result).all()
    return result, cost


def train_prior(solutions):
    c = Counter((a, b) for w in solutions for a, b in zip("^"+w, w+"$"))
    freq = Counter(a for a, b in c.elements())
    def surprise(w):
        return sum(np.log2((freq[a]+5)/(c[a, b]+1)) for a, b in zip("^"+w, w+"$"))
    return surprise


class Menu:
    """A compiled, immutable schedule. Each schedule covers the identical atom strings."""
    def __init__(self, lib=(), prior=None, replay=None):
        self.lib = lib
        if replay is None:
            scripts = {w: render(w, lib) for w in words()}
            def key(w):
                l = scripts[w].index(":")
                return (l + (0.18*prior(w) if prior else 0), len(w), w)
            order = sorted(scripts, key=key)
        else:
            order = list(replay)
            scripts = {w: render(w, lib) for w in order}
        self.order = order
        self.programs = [(scripts[w], repeat) for w in order for repeat in MODES]
        records = [bytes([int(rep)])+unpack(s, lib).encode().ljust(9, b"\0")
                   for s, rep in self.programs]
        self.raw = b"".join(records)
        assert len(set(records)) == len(self.programs) and len(self.raw) == len(records)*10


def witness(w, spec):
    """Path with the candidate's colour pattern twice. Only the end of the second copy has weight."""
    labels = [1]
    for op in w:
        if op == "n":
            labels.append(0)
        else:
            labels[-1] = ord(op)-96
    labels.extend(labels[1:])
    endpoint = len(labels)-1
    lo, hi = spec.n_nodes_range
    labels.extend([0] * max(0, lo - len(labels)))
    n = len(labels)
    if (spec.mode != "general_graph" or not spec.has_node_feats or spec.d_cont != 1
            or not lo <= n <= min(hi, 63) or spec.noise_std != 0
            or not set(labels).issubset(spec.observed_states)):
        raise ValueError("Witness outside supported noiseless query domain")
    x = np.zeros((n, 1))
    x[endpoint] = 1
    g = GraphInstance(n, [(i, i+1) for i in range(n-1)], np.array(labels), 0, x)
    if spec.valid_fn is not None and not spec.valid_fn(g):
        raise ValueError("Rejected witness")
    return g


@dataclass
class Answer:
    script: str = ""
    repeat: bool = False
    work: int = 0
    trials: int = 0
    calls: int = 0
    rollbacks: int = 0
    queries: int = 0
    first: str = ""
    status: str = "budget"


def solve(menu, train, confirm, ask, budget=CAP, split=3, rewrite=None, spec=None):
    """Backtrack on challenge failures, then at most one active counterexample.
    The independent confirmation set can veto the final answer only once.
    """
    stat = (C.c_int*4)(budget, 0, 0, 0)
    start = 0
    a = Answer()
    while True:
        idx = native.scan(train, len(train), menu.raw, len(menu.programs), start, split, stat)
        if idx == -2:
            raise RuntimeError("Boolean expansion did not converge")
        if idx < 0:
            if stat[0] > 30:
                a.status = "exhausted"
            break
        s, rep = menu.programs[idx]
        w = unpack(s, menu.lib)
        if not a.first:
            a.first = w + ("*" if rep else "")
        if not rep and ask is not None and not a.queries:
            # Seed cannot reach a distance of 2h in h hops. Repetition can.
            if spec is None:
                raise ValueError("Active search requires an explicit query domain")
            q = witness(w, spec)
            y = ask(q)
            a.queries = 1
            train = (Row*(len(train)+1))(*train, pack([q], [y])[0])
            if abs(y) > 1.e-8:
                stat[3] += 1
                start = idx+1
                continue
        final = menu.lib if rewrite is None else rewrite
        s2 = s if rewrite is None else render(w, final)
        assert unpack(s2, final) == w
        ix = native.scan(confirm, len(confirm), menu.raw[10*idx:10*idx+10],
                         1, 0, len(confirm), stat)
        if ix == -2:
            raise RuntimeError("confirmation iteration error")
        if ix == 0:
            a.script, a.repeat, a.status = s2, rep, "accepted"
        else:
            a.status = "veto_or_budget"
        break
    a.work, a.trials, a.calls, a.rollbacks = budget-stat[0], stat[1], stat[2], stat[3]
    return a
