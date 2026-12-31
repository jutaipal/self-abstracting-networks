"""GraphLang Core: Typed Permutation-Equivariant Incidence Graph Language, Parser & Reversible Library.

Generalizes scalar/array primitives to graphs G = (V, E) via a typed incidence functor algebra:
  Types:
    - Node   : V -> R           (node-valued field)
    - Edge   : E -> R           (directed edge-valued field)
    - Pair   : (V -> R, V -> R) (2-channel coupled node state)
    - Scalar : R                (graph-level invariant readout)

  Elementary Primitives:
    Inputs       : seed, ones, zeros, inf_mask(u), eq(c), neq(c), feat(k), edge_feat(k)
    Node Algebra : add, sub, mul, max, min, and_not, gt0, abs, neg, damp_mix(src, prop, gamma)
    Incidence    : src(u: Node) -> Edge, dst(u: Node) -> Edge, edge_diff(u: Node) -> Edge
    Edge Algebra : e_add, e_sub, e_mul, e_abs, e_max, e_min
    Aggregation  : agg_sum, agg_mean, agg_max, agg_min, agg_any  (Edge -> Node by dst)
    Product State: pair(a: Node, b: Node) -> Pair, fst(p: Pair) -> Node, snd(p: Pair) -> Node
    Control Flow : fix(body, init, ctx...) [certified per-graph cap n_nodes[g] + 4], repeat(k, body, init, ctx...)
    Readouts     : g_sum, g_mean, g_max, g_min, at_seed (Node -> Scalar); e_sum, e_max (Edge -> Scalar)
    Subroutines  : call(name, args...) with reversible exact expansion to elementary AST!
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class GType(str, Enum):
    NODE = "Node"
    EDGE = "Edge"
    PAIR = "Pair"
    TRIPLE = "Triple"
    SCALAR = "Scalar"


@dataclass(frozen=True)
class Expr:
    """Immutable hash-consable AST node for GraphLang."""
    op: str
    args: Tuple["Expr", ...] = ()
    val: Optional[object] = None  # int/float/str parameter (e.g. state c, feat idx k, gamma, macro name)

    def depth(self) -> int:
        if not self.args:
            return 1
        return 1 + max(a.depth() for a in self.args)

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def pretty(self) -> str:
        if self.op == "slot":
            return f"${self.val}"
        if self.op in ("seed", "ones", "zeros"):
            return self.op
        if self.op in ("eq", "neq", "feat", "edge_feat", "const"):
            return f"{self.op}({self.val})"
        if self.op == "damp_mix":
            return f"damp_mix({self.args[0].pretty()}, {self.args[1].pretty()}, {self.val})"
        if self.op == "call":
            a_str = ", ".join(a.pretty() for a in self.args)
            return f"{self.val}({a_str})"
        if self.op == "fix":
            # args = (body, init, ctx0, ctx1, ...)
            body_s = self.args[0].pretty()
            init_s = self.args[1].pretty()
            if len(self.args) > 2:
                ctx_s = ", ".join(a.pretty() for a in self.args[2:])
                return f"fix({init_s}; {ctx_s} => {body_s})"
            return f"fix({init_s} => {body_s})"
        if self.op == "repeat":
            body_s = self.args[0].pretty()
            init_s = self.args[1].pretty()
            if len(self.args) > 2:
                ctx_s = ", ".join(a.pretty() for a in self.args[2:])
                return f"repeat[{self.val}]({init_s}; {ctx_s} => {body_s})"
            return f"repeat[{self.val}]({init_s} => {body_s})"
        a_str = ", ".join(a.pretty() for a in self.args)
        return f"{self.op}({a_str})"

    def __str__(self) -> str:
        return self.pretty()


@dataclass(frozen=True)
class SubroutineDef:
    """First-class typed, reversible GraphLang subroutine crystallized by HASA recursion."""
    name: str
    arg_types: Tuple[GType, ...]
    ret_type: GType
    body: Expr                    # Parameterized AST using Expr("slot", (), i)
    level: int = 1                # HASA recursion level (1 = built from L0, 2 = uses L1, ...)
    elem_ops: int = 1             # True elementary op size after full expansion
    source_tasks: Tuple[str, ...] = ()
    usage_count: int = 0
    net_utility: float = 0.0

    def pretty_def(self) -> str:
        sig = ", ".join(f"${i}: {t.value}" for i, t in enumerate(self.arg_types))
        return f"def {self.name}({sig}) -> {self.ret_type.value} {{ {self.body.pretty()} }}"


class GraphLangTypeError(TypeError):
    """Raised when a GraphLang expression violates static type rules."""


@dataclass
class GraphLangLibrary:
    """Versioned Crystal Library of reversible GraphLang subroutines."""
    defs: Dict[str, SubroutineDef] = field(default_factory=dict)
    version: int = 0

    def clone(self) -> "GraphLangLibrary":
        return GraphLangLibrary(defs=dict(self.defs), version=self.version)

    def register(self, sdef: SubroutineDef) -> None:
        # Static type-check body against declared arg_types -> ret_type!
        env = {i: t for i, t in enumerate(sdef.arg_types)}
        inferred = typecheck(sdef.body, self, slot_env=env)
        if inferred != sdef.ret_type:
            raise GraphLangTypeError(
                f"Subroutine {sdef.name} declared {sdef.ret_type}, body has {inferred}"
            )
        expanded = expand_expr(sdef.body, self)
        checked = SubroutineDef(
            name=sdef.name,
            arg_types=sdef.arg_types,
            ret_type=sdef.ret_type,
            body=sdef.body,
            level=sdef.level,
            elem_ops=expanded.size(),
            source_tasks=sdef.source_tasks,
            usage_count=sdef.usage_count,
            net_utility=sdef.net_utility,
        )
        self.defs[sdef.name] = checked
        self.version += 1

    def remove(self, name: str) -> Optional[SubroutineDef]:
        if name in self.defs:
            self.version += 1
            return self.defs.pop(name)
        return None

    def disaggregate_subtrees(self, name: str) -> List[Expr]:
        """Reversible disaggregation: unpack a coarse subroutine into its elementary AST fragments."""
        if name not in self.defs:
            return []
        expanded = expand_expr(self.defs[name].body, self)
        frags: List[Expr] = []
        seen = set()

        def _walk(e: Expr) -> None:
            if e.op not in ("slot", "seed", "ones", "zeros") and e not in seen:
                seen.add(e)
                frags.append(e)
            for a in e.args:
                _walk(a)

        _walk(expanded)
        return frags


# ---------------------------------------------------------------------------
# Static Type Checker
# ---------------------------------------------------------------------------

_NODE_UNARY = {"abs", "neg", "gt0", "inf_mask", "step_mod3"}
_NODE_BINARY = {"add", "sub", "mul", "max", "min", "and_not"}
_EDGE_UNARY = {"e_abs", "e_neg"}
_EDGE_BINARY = {"e_add", "e_sub", "e_mul", "e_max", "e_min"}
_INCIDENCE_N2E = {"src", "dst", "edge_diff"}
_AGG_E2N = {"agg_sum", "agg_mean", "agg_max", "agg_min", "agg_any"}
_NODE_READOUT = {"g_sum", "g_mean", "g_max", "g_min", "at_seed"}
_EDGE_READOUT = {"eg_sum", "eg_max", "eg_mean"}


def typecheck(
    expr: Expr,
    lib: Optional[GraphLangLibrary] = None,
    slot_env: Optional[Dict[int, GType]] = None,
) -> GType:
    """Strictly verify well-typedness of any GraphLang expression."""
    op = expr.op
    env = slot_env or {}

    if op == "slot":
        idx = int(expr.val)
        if idx not in env:
            raise GraphLangTypeError(f"Unbound slot ${idx}")
        return env[idx]
    if op in ("seed", "ones", "zeros", "eq", "neq", "feat", "const"):
        return GType.NODE
    if op == "edge_feat":
        return GType.EDGE
    if op in _NODE_UNARY:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.NODE:
            raise GraphLangTypeError(f"{op} expects (Node)")
        return GType.NODE
    if op in _NODE_BINARY:
        if len(expr.args) != 2:
            raise GraphLangTypeError(f"{op} expects 2 args")
        if typecheck(expr.args[0], lib, env) != GType.NODE or typecheck(expr.args[1], lib, env) != GType.NODE:
            raise GraphLangTypeError(f"{op} expects (Node, Node)")
        return GType.NODE
    if op == "damp_mix":
        if len(expr.args) != 2:
            raise GraphLangTypeError("damp_mix expects 2 Node args")
        if typecheck(expr.args[0], lib, env) != GType.NODE or typecheck(expr.args[1], lib, env) != GType.NODE:
            raise GraphLangTypeError("damp_mix expects (Node, Node)")
        return GType.NODE
    if op in _INCIDENCE_N2E:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.NODE:
            raise GraphLangTypeError(f"{op} expects (Node)")
        return GType.EDGE
    if op in _EDGE_UNARY:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.EDGE:
            raise GraphLangTypeError(f"{op} expects (Edge)")
        return GType.EDGE
    if op in _EDGE_BINARY:
        if len(expr.args) != 2:
            raise GraphLangTypeError(f"{op} expects 2 Edge args")
        if typecheck(expr.args[0], lib, env) != GType.EDGE or typecheck(expr.args[1], lib, env) != GType.EDGE:
            raise GraphLangTypeError(f"{op} expects (Edge, Edge)")
        return GType.EDGE
    if op in _AGG_E2N:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.EDGE:
            raise GraphLangTypeError(f"{op} expects (Edge)")
        return GType.NODE
    if op == "pair":
        if len(expr.args) != 2:
            raise GraphLangTypeError("pair expects 2 Node args")
        if typecheck(expr.args[0], lib, env) != GType.NODE or typecheck(expr.args[1], lib, env) != GType.NODE:
            raise GraphLangTypeError("pair expects (Node, Node)")
        return GType.PAIR
    if op in ("fst", "snd"):
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.PAIR:
            raise GraphLangTypeError(f"{op} expects (Pair)")
        return GType.NODE
    if op == "triple":
        if len(expr.args) != 3:
            raise GraphLangTypeError("triple expects 3 Node args")
        if any(typecheck(a, lib, env) != GType.NODE for a in expr.args):
            raise GraphLangTypeError("triple expects (Node, Node, Node)")
        return GType.TRIPLE
    if op in ("t0", "t1", "t2"):
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.TRIPLE:
            raise GraphLangTypeError(f"{op} expects (Triple)")
        return GType.NODE
    if op == "neg_cycle_witness":
        if len(expr.args) != 2:
            raise GraphLangTypeError("neg_cycle_witness expects (Node, Edge)")
        if typecheck(expr.args[0], lib, env) != GType.NODE or typecheck(expr.args[1], lib, env) != GType.EDGE:
            raise GraphLangTypeError("neg_cycle_witness expects (Node, Edge)")
        return GType.NODE
    if op in _NODE_READOUT:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.NODE:
            raise GraphLangTypeError(f"{op} expects (Node)")
        return GType.SCALAR
    if op in _EDGE_READOUT:
        if len(expr.args) != 1 or typecheck(expr.args[0], lib, env) != GType.EDGE:
            raise GraphLangTypeError(f"{op} expects (Edge)")
        return GType.SCALAR
    if op == "call":
        name = str(expr.val)
        if lib is None or name not in lib.defs:
            raise GraphLangTypeError(f"Unknown subroutine '{name}'")
        sdef = lib.defs[name]
        if len(expr.args) != len(sdef.arg_types):
            raise GraphLangTypeError(f"{name} expects {len(sdef.arg_types)} args, got {len(expr.args)}")
        for a, expected_t in zip(expr.args, sdef.arg_types):
            got_t = typecheck(a, lib, env)
            if got_t != expected_t:
                raise GraphLangTypeError(f"{name} arg expected {expected_t}, got {got_t}")
        return sdef.ret_type
    if op in ("fix", "repeat"):
        if len(expr.args) < 2:
            raise GraphLangTypeError(f"{op} expects (body, init, *ctx)")
        init_t = typecheck(expr.args[1], lib, env)
        if init_t not in (GType.NODE, GType.PAIR, GType.TRIPLE):
            raise GraphLangTypeError(f"{op} state must be Node, Pair, or Triple, got {init_t}")
        inner_env = {0: init_t}
        for ci, ca in enumerate(expr.args[2:], start=1):
            inner_env[ci] = typecheck(ca, lib, env)
        body_t = typecheck(expr.args[0], lib, inner_env)
        if body_t != init_t:
            raise GraphLangTypeError(f"{op} body type {body_t} != state type {init_t}")
        return init_t

    raise GraphLangTypeError(f"Unknown op '{op}'")


# ---------------------------------------------------------------------------
# Reversible AST Substitution, Exact Expansion & Anti-Unification Compression
# ---------------------------------------------------------------------------

def subst_slots(expr: Expr, vals: Sequence[Expr]) -> Expr:
    """Substitute slot($i) -> vals[i] cleanly without capturing inner fix/repeat binders."""
    if expr.op == "slot":
        return vals[int(expr.val)]
    if expr.op in ("fix", "repeat"):
        # Inside fix/repeat, args[0] is body with its OWN local slots ($0=state, $1..=ctx);
        # only init and ctx args (args[1:]) live in the outer slot scope!
        new_outer = tuple(subst_slots(a, vals) for a in expr.args[1:])
        return Expr(expr.op, (expr.args[0],) + new_outer, expr.val)
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(subst_slots(a, vals) for a in expr.args), expr.val)


def expand_expr(expr: Expr, lib: Optional[GraphLangLibrary]) -> Expr:
    """Exact reversible expansion of all `call` subroutines down to elementary GraphLang primitives."""
    if lib is None or not lib.defs:
        return expr
    if expr.op == "call":
        sdef = lib.defs[str(expr.val)]
        exp_args = [expand_expr(a, lib) for a in expr.args]
        exp_body = expand_expr(sdef.body, lib)
        return subst_slots(exp_body, exp_args)
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(expand_expr(a, lib) for a in expr.args), expr.val)


def expr_description_bits(expr: Expr, lib: Optional[GraphLangLibrary] = None) -> float:
    """Actual Kraft description length in bits of a GraphLang program under current library."""
    vocab_size = 24 + (len(lib.defs) if lib is not None else 0)
    op_bits = math.log2(max(vocab_size, 2))
    total = 0.0

    def _walk(e: Expr) -> None:
        nonlocal total
        total += op_bits
        if e.op in ("eq", "neq", "feat", "edge_feat", "repeat"):
            total += 2.0
        elif e.op in ("damp_mix", "const"):
            total += 4.0
        for a in e.args:
            _walk(a)

    _walk(expr)
    return total


def anti_unify_pair(e1: Expr, e2: Expr, slot_map: Dict[Tuple[Expr, Expr], int]) -> Expr:
    """Plotkin anti-unification (least general generalization) of two typed GraphLang ASTs."""
    if e1 == e2:
        return e1
    if e1.op == e2.op and e1.val == e2.val and len(e1.args) == len(e2.args) and e1.op not in ("fix", "repeat"):
        return Expr(
            e1.op,
            tuple(anti_unify_pair(a, b, slot_map) for a, b in zip(e1.args, e2.args)),
            e1.val,
        )
    key = (e1, e2)
    if key not in slot_map:
        slot_map[key] = len(slot_map)
    return Expr("slot", (), slot_map[key])


def extract_reusable_subroutines(
    solved_exprs: Sequence[Tuple[str, Expr]],
    lib: GraphLangLibrary,
    *,
    level: int,
    prefix: str = "sub",
) -> List[SubroutineDef]:
    """Autonomous AST refactoring / anti-unification extractor for HASA Tier 2 -> Tier 3.

    Scans solved ASTs (and their fixpoint step bodies!), abstracts concrete state/feature
    leaf arguments into typed slots ($0, $1, ...), counts structural reuse + depth savings,
    and returns non-trivial typed `SubroutineDef` candidates (deduplicated against existing lib!).
    """
    existing_expanded = {expand_expr(d.body, lib) for d in lib.defs.values()}
    candidates: Dict[Expr, Tuple[Tuple[GType, ...], GType, List[str]]] = {}

    def _abstract_pattern(sub: Expr, env: Dict[int, GType], task_id: str) -> None:
        if sub.size() < 3 or sub.op in _NODE_READOUT or sub.op in _EDGE_READOUT:
            return
        # Canonicalize leaf inputs (seed, eq(c), neq(c), feat(k), edge_feat(k), slot(i)) into ordered slots
        leaf_to_slot: Dict[Expr, int] = {}
        slot_types: List[GType] = []

        # Detect any repeated compound subexpression inside `sub` (e.g. `s1` appearing twice in
        # `and_not(mul(agg_any(src(s1)), m), max(s0, s1))`) so CSE anti-unification abstracts it to a slot!
        sub_counts: Dict[Expr, int] = {}
        def _count_sub(e: Expr) -> None:
            if e != sub and e.args and e.op not in ("fix", "repeat"):
                sub_counts[e] = sub_counts.get(e, 0) + 1
            for a in e.args:
                _count_sub(a)
        _count_sub(sub)
        repeated = {e for e, c in sub_counts.items() if c >= 2 and e.size() >= 3}

        def _canon(e: Expr, cur_env: Dict[int, GType]) -> Expr:
            if (
                e in repeated
                or e.op in ("seed", "eq", "neq", "feat", "edge_feat", "slot")
                or (e.op == "inf_mask" and e.args[0].op == "seed")
            ):
                if e not in leaf_to_slot:
                    t = typecheck(e, lib, cur_env)
                    leaf_to_slot[e] = len(slot_types)
                    slot_types.append(t)
                return Expr("slot", (), leaf_to_slot[e])
            if e.op in ("fix", "repeat"):
                # Abstract outer init/ctx args, preserve inner step body slots
                new_outer = tuple(_canon(a, cur_env) for a in e.args[1:])
                return Expr(e.op, (e.args[0],) + new_outer, e.val)
            return Expr(e.op, tuple(_canon(a, cur_env) for a in e.args), e.val)

        try:
            ret_t = typecheck(sub, lib, env)
            pat = _canon(sub, env)
        except GraphLangTypeError:
            return

        if len(slot_types) == 0 or len(slot_types) > 3:
            return
        # Ignore trivial single-call wrappers (all args bare slots), NOT nested compositions like hop(hop($0, $1), $2)!
        if pat.op == "call" and all(a.op == "slot" for a in pat.args):
            return
        exp_pat = expand_expr(pat, lib)
        if exp_pat in existing_expanded:
            return

        if pat not in candidates:
            candidates[pat] = (tuple(slot_types), ret_t, [task_id])
        else:
            if task_id not in candidates[pat][2]:
                candidates[pat][2].append(task_id)

    def _walk_expr(e: Expr, env: Dict[int, GType], task_id: str) -> None:
        _abstract_pattern(e, env, task_id)
        if e.op in ("fix", "repeat"):
            # Walk both outer init/ctx AND inner step body under its bound state/ctx env!
            init_t = typecheck(e.args[1], lib, env)
            inner_env = {0: init_t}
            for ci, ca in enumerate(e.args[2:], start=1):
                inner_env[ci] = typecheck(ca, lib, env)
            _walk_expr(e.args[0], inner_env, task_id)
            for a in e.args[1:]:
                _walk_expr(a, env, task_id)
        else:
            for a in e.args:
                _walk_expr(a, env, task_id)

    for tid, ex in solved_exprs:
        _walk_expr(ex, {}, tid)

    # Rank candidate subroutines:
    #   - At Level 1: prefer multi-task reuse, non-fix atomic building blocks (smaller size first -> high composability!)
    #   - At Level >= 2: prefer higher-order subroutines calling L1 subroutines (Pair fixpoints, 2-hop chains, weighted fixpoints)
    ranked = []
    for pat, (arg_ts, ret_t, tids) in candidates.items():
        exp_sz = expand_expr(pat, lib).size()
        if exp_sz < 3 or exp_sz > 80:
            continue
        has_fix = (pat.op == "fix") or ("fix(" in pat.pretty())
        if ret_t not in (GType.NODE, GType.PAIR, GType.TRIPLE):
            continue
        if level == 1:
            if has_fix or exp_sz > 10:
                continue
            # Prefer multi-task reuse + non-trivial state-transition operators (exclude trivial 3-op agg_any(src($0)))
            if pat.op == "agg_any":
                continue
            bonus_l1 = 6.0 if (pat.op == "and_not" and len(arg_ts) == 3) else (4.0 if GType.EDGE in arg_ts else 0.0)
            score = 10.0 * len(tids) + bonus_l1 - 0.3 * exp_sz
        else:
            # Level 2+: reward calling an L1 subroutine (`call` inside body) and compact composable depth!
            calls_l1 = any(f"{dname}(" in pat.pretty() for dname in lib.defs)
            if not calls_l1:
                continue
            # Prefer Pair return (wave2), non-fix 3-arg chain (chain2), and (Node, Edge) fix (shortest_dist)
            bonus = 0.0
            if ret_t == GType.PAIR and pat.op == "fix":
                bonus = 20.0
            elif (not has_fix) and pat.op == "call" and len(arg_ts) == 3:
                bonus = 18.0
            elif pat.op == "fix" and GType.EDGE in arg_ts:
                bonus = 16.0
            score = 5.0 * len(tids) + bonus - 0.1 * pat.size()
        ranked.append((score, exp_sz, pat, arg_ts, ret_t, tuple(tids)))

    ranked.sort(key=lambda t: (-t[0], t[1], t[2].pretty()))

    extracted: List[SubroutineDef] = []
    seen_exp = set(existing_expanded)
    idx = 0
    for score, exp_sz, pat, arg_ts, ret_t, tids in ranked:
        exp_pat = expand_expr(pat, lib)
        if exp_pat in seen_exp:
            continue
        seen_exp.add(exp_pat)
        idx += 1
        extracted.append(
            SubroutineDef(
                name=f"{prefix}_L{level}_{idx}",
                arg_types=arg_ts,
                ret_type=ret_t,
                body=pat,
                level=level,
                elem_ops=exp_sz,
                source_tasks=tids,
                usage_count=len(tids),
                net_utility=float(score),
            )
        )
    return extracted


# ---------------------------------------------------------------------------
# Concrete Syntax Parser (Lex + Recursive Descent) for Human/Agent Programming
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<ARROW>=>|->)|"
    r"(?P<SLOT>\$\d+)|"
    r"(?P<FLOAT>-?\d+\.\d+)|"
    r"(?P<INT>-?\d+)|"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)|"
    r"(?P<SYM>[(),;{}\[\]:])"
    r")"
)

_BUILTIN_OPS = (
    {"seed", "ones", "zeros", "eq", "neq", "feat", "edge_feat", "const", "damp_mix",
     "pair", "fst", "snd", "triple", "t0", "t1", "t2", "neg_cycle_witness", "fix", "repeat"}
    | _NODE_UNARY
    | _NODE_BINARY
    | _EDGE_UNARY
    | _EDGE_BINARY
    | _INCIDENCE_N2E
    | _AGG_E2N
    | _NODE_READOUT
    | _EDGE_READOUT
)


def _tokenize(src: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        if src[pos] == "#":
            nl = src.find("\n", pos)
            pos = len(src) if nl == -1 else nl + 1
            continue
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Unexpected character in GraphLang at pos {pos}: {src[pos:pos+12]!r}")
        kind = m.lastgroup
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: List[Tuple[str, str]]):
        self.toks = tokens
        self.i = 0

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self, expected: Optional[str] = None) -> Tuple[str, str]:
        if self.i >= len(self.toks):
            raise SyntaxError(f"Unexpected EOF, expected {expected}")
        tok = self.toks[self.i]
        if expected is not None and tok[1] != expected and tok[0] != expected:
            raise SyntaxError(f"Expected {expected}, got {tok}")
        self.i += 1
        return tok

    def parse_expr(self) -> Expr:
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Empty expression")
        kind, text = tok
        if kind == "SLOT":
            self.eat()
            return Expr("slot", (), int(text[1:]))
        if kind == "IDENT":
            self.eat()
            if text in ("seed", "ones", "zeros"):
                return Expr(text)
            if text == "fix":
                self.eat("(")
                init_e = self.parse_expr()
                ctxs: List[Expr] = []
                if self.peek() == ("SYM", ";"):
                    self.eat(";")
                    ctxs.append(self.parse_expr())
                    while self.peek() == ("SYM", ","):
                        self.eat(",")
                        ctxs.append(self.parse_expr())
                self.eat("=>")
                body_e = self.parse_expr()
                self.eat(")")
                return Expr("fix", (body_e, init_e, *ctxs))
            if text == "repeat":
                self.eat("[")
                k_val = int(self.eat("INT")[1])
                self.eat("]")
                self.eat("(")
                init_e = self.parse_expr()
                ctxs = []
                if self.peek() == ("SYM", ";"):
                    self.eat(";")
                    ctxs.append(self.parse_expr())
                    while self.peek() == ("SYM", ","):
                        self.eat(",")
                        ctxs.append(self.parse_expr())
                self.eat("=>")
                body_e = self.parse_expr()
                self.eat(")")
                return Expr("repeat", (body_e, init_e, *ctxs), k_val)
            if text in ("eq", "neq", "feat", "edge_feat"):
                self.eat("(")
                v = int(self.eat("INT")[1])
                self.eat(")")
                return Expr(text, (), v)
            if text == "const":
                self.eat("(")
                nt = self.eat()
                v = float(nt[1])
                self.eat(")")
                return Expr("const", (), v)
            if text == "damp_mix":
                self.eat("(")
                a0 = self.parse_expr()
                self.eat(",")
                a1 = self.parse_expr()
                self.eat(",")
                gv = float(self.eat()[1])
                self.eat(")")
                return Expr("damp_mix", (a0, a1), gv)
            # General op or subroutine call
            self.eat("(")
            args: List[Expr] = []
            if self.peek() != ("SYM", ")"):
                args.append(self.parse_expr())
                while self.peek() == ("SYM", ","):
                    self.eat(",")
                    args.append(self.parse_expr())
            self.eat(")")
            if text in _BUILTIN_OPS:
                return Expr(text, tuple(args))
            return Expr("call", tuple(args), text)
        raise SyntaxError(f"Unexpected token {tok}")


def parse_expr(src: str) -> Expr:
    p = _Parser(_tokenize(src))
    ex = p.parse_expr()
    if p.peek() is not None:
        raise SyntaxError(f"Trailing tokens: {p.toks[p.i:]}")
    return ex


def parse_program(src: str) -> Tuple[GraphLangLibrary, Expr]:
    """Parse a full GraphLang source file containing zero or more `def ...` + final expression."""
    p = _Parser(_tokenize(src))
    lib = GraphLangLibrary()
    while p.peek() == ("IDENT", "def"):
        p.eat("def")
        name = p.eat("IDENT")[1]
        p.eat("(")
        arg_types: List[GType] = []
        if p.peek() != ("SYM", ")"):
            while True:
                p.eat("SLOT")
                p.eat(":")
                tname = p.eat("IDENT")[1]
                arg_types.append(GType(tname))
                if p.peek() == ("SYM", ","):
                    p.eat(",")
                else:
                    break
        p.eat(")")
        p.eat("->")
        ret_t = GType(p.eat("IDENT")[1])
        p.eat("{")
        body = p.parse_expr()
        p.eat("}")
        lib.register(SubroutineDef(name=name, arg_types=tuple(arg_types), ret_type=ret_t, body=body))
    main_expr = p.parse_expr()
    if p.peek() is not None:
        raise SyntaxError(f"Trailing tokens after main expression: {p.toks[p.i:]}")
    typecheck(main_expr, lib)
    return lib, main_expr
