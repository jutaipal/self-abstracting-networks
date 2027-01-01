"""Algebraic + FHS-Semantic E-Graph Confluent Rewrite Compiler (`san/lang/egraph.py`).

Pure Python/NumPy (ZERO torch dependency!). Unifies RSGL v0.4's union-find AC e-graph saturation
with `san.fhs`'s cross-probe functional equivalence collapsing into a single MDL-optimal compiler:

  1. Hash-consed Union-Find `EGraph` over typed algebraic, graph-message-passing, and Boolean ASTs.
  2. Confluent rewrite saturation covering:
       - AC canonicalization & constant folding (`ADD`, `MUL`, `SUB`, `NEG`, `DIV_SAFE`, `SQ`)
       - Idempotency & annihilators (`STEP(STEP(x)) = STEP(x)`, `RELU(RELU(x)) = RELU(x)`,
         `ABS(SQ(x)) = SQ(x)`, `AND(x, NOT(x)) = 0`, `XOR(x, x) = 0`, `OR(x, NOT(x)) = 1`)
       - Graph-operator algebraic identities (`SUB(x, NBR_MEAN(x)) = L_NORM(x)`,
         `ADD(L_NORM(x), NBR_MEAN(x)) = x`, `MUL(x, x) = SQ(x)`)
       - De Morgan Boolean canonicalization
  3. **FHS Semantic-Equivalence E-Class Merging:** Given an independent probe dataset, merges
     syntactically distinct subgraphs (e.g., a 4-NAND reconvergent XOR circuit vs 1-op `XOR(a, b)`,
     or different neural/symbolic topologies implementing the same function!) when probe equivalence
     holds within strict tolerance (`norm_rmse < tol`), followed by globally optimal Bellman-Ford
     minimum-MDL / minimum-FLOP extraction!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


COMMUTATIVE_OPS: Set[str] = {"ADD", "MUL", "AND", "OR", "XOR"}

# Structural MDL bit cost + approximate FLOPs per AST op
OP_MDL_BITS: Dict[str, float] = {
    "CONST": 3.0,
    "VAR": 3.0,
    "NEG": 2.5,
    "NOT": 2.5,
    "ABS": 3.0,
    "SQ": 3.0,
    "TANH": 4.0,
    "RELU": 3.0,
    "STEP": 3.5,
    "LOG1P": 4.0,
    "NBR_SUM": 4.5,
    "NBR_MEAN": 4.5,
    "L_NORM": 4.5,
    "W_NBR_SUM": 5.0,
    "ADD": 3.0,
    "SUB": 3.5,
    "MUL": 3.5,
    "DIV_SAFE": 4.5,
    "AND": 3.0,
    "OR": 3.0,
    "NAND": 3.2,
    "NOR": 3.2,
    "XOR": 3.5,
}

OP_FLOPS: Dict[str, int] = {
    "CONST": 0, "VAR": 0, "NEG": 1, "NOT": 1, "ABS": 1, "SQ": 1,
    "TANH": 6, "RELU": 1, "STEP": 1, "LOG1P": 6,
    "NBR_SUM": 8, "NBR_MEAN": 9, "L_NORM": 10, "W_NBR_SUM": 10,
    "ADD": 1, "SUB": 1, "MUL": 1, "DIV_SAFE": 4,
    "AND": 1, "OR": 1, "NAND": 2, "NOR": 2, "XOR": 2,
}


@dataclass(frozen=True)
class Expr:
    """Immutable typed expression AST node."""

    op: str
    args: Tuple["Expr", ...] = ()
    val: Optional[Any] = None  # float for CONST, str for VAR

    def describe(self) -> str:
        if self.op == "CONST":
            v = float(self.val)
            return str(int(v)) if abs(v - round(v)) < 1e-9 else f"{v:.3g}"
        if self.op == "VAR":
            return str(self.val)
        inner = ", ".join(a.describe() for a in self.args)
        return f"{self.op}({inner})"

    def mdl_bits(self) -> float:
        return OP_MDL_BITS.get(self.op, 4.0) + sum(a.mdl_bits() for a in self.args)

    def flops(self) -> int:
        return OP_FLOPS.get(self.op, 2) + sum(a.flops() for a in self.args)

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)


def Const(v: float) -> Expr:
    return Expr("CONST", (), round(float(v), 8))


def Var(name: str) -> Expr:
    return Expr("VAR", (), str(name))


def Op(op: str, *args: Expr) -> Expr:
    return Expr(op, tuple(args), None)


def eval_expr_numpy(
    expr: Expr,
    env: Dict[str, np.ndarray],
    *,
    A: Optional[np.ndarray] = None,
    A_norm: Optional[np.ndarray] = None,
    L_norm: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate an `Expr` over a probe batch (supports graph ops, continuous algebra, and Boolean logic)."""
    op = expr.op
    if op == "CONST":
        ref = next(iter(env.values()))
        return np.full_like(ref, float(expr.val), dtype=np.float64)
    if op == "VAR":
        return np.asarray(env[str(expr.val)], dtype=np.float64)

    vals = [eval_expr_numpy(a, env, A=A, A_norm=A_norm, L_norm=L_norm, W=W) for a in expr.args]
    if op == "NEG":
        return -vals[0]
    if op == "NOT":
        return 1.0 - vals[0]
    if op == "ABS":
        return np.abs(vals[0])
    if op == "SQ":
        return vals[0] * vals[0]
    if op == "TANH":
        return np.tanh(vals[0])
    if op == "RELU":
        return np.maximum(vals[0], 0.0)
    if op == "STEP":
        return (vals[0] > 0.5).astype(np.float64)
    if op == "LOG1P":
        return np.log1p(np.maximum(vals[0], 0.0))
    if op == "NBR_SUM":
        assert A is not None
        return np.einsum("...ij,...j->...i", A, vals[0])
    if op == "NBR_MEAN":
        assert A_norm is not None
        return np.einsum("...ij,...j->...i", A_norm, vals[0])
    if op == "L_NORM":
        assert L_norm is not None
        return np.einsum("...ij,...j->...i", L_norm, vals[0])
    if op == "W_NBR_SUM":
        assert W is not None
        return np.einsum("...ij,...j->...i", W, vals[0])
    if op == "ADD":
        return vals[0] + vals[1]
    if op == "SUB":
        return vals[0] - vals[1]
    if op == "MUL":
        return vals[0] * vals[1]
    if op == "DIV_SAFE":
        return vals[0] / (1.0 + np.abs(vals[1]))
    if op == "AND":
        return vals[0] * vals[1]
    if op == "NAND":
        return 1.0 - vals[0] * vals[1]
    if op == "OR":
        return vals[0] + vals[1] - vals[0] * vals[1]
    if op == "NOR":
        return (1.0 - vals[0]) * (1.0 - vals[1])
    if op == "XOR":
        return vals[0] + vals[1] - 2.0 * vals[0] * vals[1]
    raise ValueError(f"Unknown op: {op}")


# ==============================================================================
# Union-Find E-Graph with Confluent Saturation + FHS Semantic Merging
# ==============================================================================
ENode = Tuple[str, Tuple[int, ...], Optional[Any]]  # (op, canonical_child_eclass_ids, val)


class EGraph:
    """Hash-consed Union-Find E-Graph supporting algebraic saturation & FHS semantic merging."""

    def __init__(self) -> None:
        self.parent: List[int] = []
        self.classes: Dict[int, Set[ENode]] = {}
        self.hashcons: Dict[ENode, int] = {}

    def find(self, cid: int) -> int:
        root = cid
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[cid] != root:
            nxt = self.parent[cid]
            self.parent[cid] = root
            cid = nxt
        return root

    def _canon_enode(self, node: ENode) -> ENode:
        op, ch, val = node
        c_ch = tuple(self.find(c) for c in ch)
        if op in COMMUTATIVE_OPS and len(c_ch) == 2 and c_ch[0] > c_ch[1]:
            c_ch = (c_ch[1], c_ch[0])
        return (op, c_ch, val)

    def add_enode(self, node: ENode) -> int:
        cn = self._canon_enode(node)
        if cn in self.hashcons:
            return self.find(self.hashcons[cn])
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes[cid] = {cn}
        self.hashcons[cn] = cid
        return cid

    def add_expr(self, expr: Expr) -> int:
        c_ids = tuple(self.add_expr(a) for a in expr.args)
        return self.add_enode((expr.op, c_ids, expr.val))

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra > rb:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.classes[ra].update(self.classes.pop(rb))
        return True

    def rebuild(self) -> None:
        """Restore hashcons & congruence invariants after union merges."""
        changed = True
        while changed:
            changed = False
            new_hc: Dict[ENode, int] = {}
            merges: List[Tuple[int, int]] = []
            for cid in list(self.classes.keys()):
                rc = self.find(cid)
                if rc != cid:
                    continue
                new_nodes: Set[ENode] = set()
                for nd in self.classes[rc]:
                    cn = self._canon_enode(nd)
                    new_nodes.add(cn)
                    if cn in new_hc:
                        if self.find(new_hc[cn]) != rc:
                            merges.append((new_hc[cn], rc))
                    else:
                        new_hc[cn] = rc
                self.classes[rc] = new_nodes
            self.hashcons = new_hc
            for u, v in merges:
                if self.union(u, v):
                    changed = True

    def _const_val(self, cid: int) -> Optional[float]:
        rc = self.find(cid)
        for op, ch, val in self.classes.get(rc, ()):
            if op == "CONST":
                return float(val)
        return None

    def _find_unary_child(self, cid: int, target_op: str) -> List[int]:
        rc = self.find(cid)
        return [ch[0] for op, ch, _ in self.classes.get(rc, ()) if op == target_op and len(ch) == 1]

    def saturate(self, max_iters: int = 12, rule_order: Optional[Sequence[str]] = None) -> int:
        """Apply confluent algebraic, Boolean, and graph-operator rewrites to fixed point!"""
        default_rules = (
            "const_fold",
            "identities_annihilators",
            "double_involution",
            "idempotency",
            "graph_laplacian",
            "boolean_laws",
            "comm_assoc_collect",
        )
        rules = list(default_rules if rule_order is None else rule_order)
        total_merges = 0

        for _ in range(max_iters):
            merges_to_do: List[Tuple[int, int]] = []
            snapshot = [(rc, list(nodes)) for rc, nodes in list(self.classes.items()) if self.find(rc) == rc]

            for rule in rules:
                for rc, nodes in snapshot:
                    for op, ch, val in nodes:
                        if rule == "const_fold":
                            if len(ch) == 1:
                                c0 = self._const_val(ch[0])
                                if c0 is not None:
                                    if op == "NEG":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(-c0, 8)))))
                                    elif op == "NOT":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(1.0 - c0, 8)))))
                                    elif op == "ABS":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(abs(c0), 8)))))
                                    elif op == "SQ":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(c0 * c0, 8)))))
                            elif len(ch) == 2:
                                c0, c1 = self._const_val(ch[0]), self._const_val(ch[1])
                                if c0 is not None and c1 is not None:
                                    if op == "ADD":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(c0 + c1, 8)))))
                                    elif op == "SUB":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(c0 - c1, 8)))))
                                    elif op == "MUL":
                                        merges_to_do.append((rc, self.add_enode(("CONST", (), round(c0 * c1, 8)))))

                        elif rule == "identities_annihilators" and len(ch) == 2:
                            a, b = self.find(ch[0]), self.find(ch[1])
                            ca, cb = self._const_val(a), self._const_val(b)
                            if op == "ADD":
                                if ca == 0.0:
                                    merges_to_do.append((rc, b))
                                if cb == 0.0:
                                    merges_to_do.append((rc, a))
                                if a == b:
                                    c2 = self.add_enode(("CONST", (), 2.0))
                                    merges_to_do.append((rc, self.add_enode(("MUL", (c2, a), None))))
                            elif op == "SUB":
                                if cb == 0.0:
                                    merges_to_do.append((rc, a))
                                if a == b:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 0.0))))
                            elif op == "MUL":
                                if ca == 0.0 or cb == 0.0:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 0.0))))
                                if ca == 1.0:
                                    merges_to_do.append((rc, b))
                                if cb == 1.0:
                                    merges_to_do.append((rc, a))
                                if a == b:
                                    merges_to_do.append((rc, self.add_enode(("SQ", (a,), None))))
                            elif op == "DIV_SAFE" and ca == 0.0:
                                merges_to_do.append((rc, self.add_enode(("CONST", (), 0.0))))

                        elif rule == "double_involution" and len(ch) == 1:
                            a = self.find(ch[0])
                            if op in ("NEG", "NOT"):
                                for inner in self._find_unary_child(a, op):
                                    merges_to_do.append((rc, inner))
                            if op == "NEG":
                                # NEG(SUB(x, y)) -> SUB(y, x)
                                for o2, c2, _ in list(self.classes.get(a, ())):
                                    if o2 == "SUB" and len(c2) == 2:
                                        merges_to_do.append((rc, self.add_enode(("SUB", (c2[1], c2[0]), None))))

                        elif rule == "idempotency" and len(ch) == 1:
                            a = self.find(ch[0])
                            if op in ("STEP", "RELU", "ABS"):
                                for inner in self._find_unary_child(a, op):
                                    merges_to_do.append((rc, a))
                                if op == "ABS":
                                    for _ in self._find_unary_child(a, "SQ"):
                                        merges_to_do.append((rc, a))

                        elif rule == "graph_laplacian" and len(ch) == 2:
                            a, b = self.find(ch[0]), self.find(ch[1])
                            if op == "SUB":
                                # SUB(x, NBR_MEAN(x)) <-> L_NORM(x)!
                                for m_arg in self._find_unary_child(b, "NBR_MEAN"):
                                    if self.find(m_arg) == a:
                                        merges_to_do.append((rc, self.add_enode(("L_NORM", (a,), None))))
                            elif op == "ADD":
                                # ADD(L_NORM(x), NBR_MEAN(x)) -> x!
                                for lx in self._find_unary_child(a, "L_NORM"):
                                    if any(self.find(mx) == self.find(lx) for mx in self._find_unary_child(b, "NBR_MEAN")):
                                        merges_to_do.append((rc, self.find(lx)))
                                for lx in self._find_unary_child(b, "L_NORM"):
                                    if any(self.find(mx) == self.find(lx) for mx in self._find_unary_child(a, "NBR_MEAN")):
                                        merges_to_do.append((rc, self.find(lx)))

                        elif rule == "boolean_laws" and len(ch) == 2:
                            a, b = self.find(ch[0]), self.find(ch[1])
                            na_list = [self.find(u) for u in self._find_unary_child(a, "NOT")]
                            nb_list = [self.find(u) for u in self._find_unary_child(b, "NOT")]
                            if op == "AND":
                                if a == b:
                                    merges_to_do.append((rc, a))
                                if a in nb_list or b in na_list:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 0.0))))
                            elif op == "OR":
                                if a == b:
                                    merges_to_do.append((rc, a))
                                if a in nb_list or b in na_list:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 1.0))))
                            elif op == "XOR":
                                if a == b:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 0.0))))
                                if a in nb_list or b in na_list:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 1.0))))
                            elif op == "NAND":
                                if a == b:
                                    merges_to_do.append((rc, self.add_enode(("NOT", (a,), None))))
                                if a in nb_list or b in na_list:
                                    merges_to_do.append((rc, self.add_enode(("CONST", (), 1.0))))
                                # NAND(NOT(x), NOT(y)) -> OR(x, y)!
                                for x_in in na_list:
                                    for y_in in nb_list:
                                        merges_to_do.append((rc, self.add_enode(("OR", (x_in, y_in), None))))

                        elif rule == "comm_assoc_collect" and len(ch) == 2:
                            # ADD(SUB(x, y), y) -> x
                            a, b = self.find(ch[0]), self.find(ch[1])
                            if op == "ADD":
                                for o2, c2, _ in list(self.classes.get(a, ())):
                                    if o2 == "SUB" and self.find(c2[1]) == b:
                                        merges_to_do.append((rc, self.find(c2[0])))
                                for o2, c2, _ in list(self.classes.get(b, ())):
                                    if o2 == "SUB" and self.find(c2[1]) == a:
                                        merges_to_do.append((rc, self.find(c2[0])))

            did = 0
            for u, v in merges_to_do:
                if self.union(u, v):
                    did += 1
            if did == 0:
                break
            total_merges += did
            self.rebuild()

        return total_merges

    def extract_all_min_mdl(self) -> Tuple[Dict[int, Expr], Dict[int, float]]:
        """Globally optimal Bellman-Ford extraction of minimum-MDL equivalent AST for every e-class."""
        best_cost: Dict[int, float] = {}
        best_expr: Dict[int, Expr] = {}

        for _ in range(len(self.classes) + 4):
            changed = False
            for rc, nodes in self.classes.items():
                if self.find(rc) != rc:
                    continue
                for op, ch, val in nodes:
                    if all(self.find(c) in best_cost for c in ch):
                        c_args = tuple(best_expr[self.find(c)] for c in ch)
                        cost = OP_MDL_BITS.get(op, 4.0) + sum(best_cost[self.find(c)] for c in ch)
                        cand = Expr(op, c_args, val)
                        if (rc not in best_cost) or (cost + 1e-9 < best_cost[rc]) or (
                            abs(cost - best_cost[rc]) <= 1e-9 and cand.describe() < best_expr[rc].describe()
                        ):
                            best_cost[rc] = cost
                            best_expr[rc] = cand
                            changed = True
            if not changed:
                break
        return best_expr, best_cost

    def extract(self, cid: int) -> Expr:
        best_expr, _ = self.extract_all_min_mdl()
        return best_expr[self.find(cid)]

    def merge_fhs_semantic_equivalences(
        self,
        env_probe: Dict[str, np.ndarray],
        *,
        A: Optional[np.ndarray] = None,
        A_norm: Optional[np.ndarray] = None,
        L_norm: Optional[np.ndarray] = None,
        W: Optional[np.ndarray] = None,
        tol_rmse: float = 1e-6,
    ) -> int:
        """FHS Cross-Probe Functional-Equivalence E-Class Merging!

        Evaluates the cheapest representative of every e-class on an independent probe batch
        and merges e-classes whose functional outputs coincide within `tol_rmse` (e.g., merging
        a 4-NAND reconvergent XOR DAG with 1-op `XOR(a, b)` automatically!), then rebuilds!
        """
        best_expr, _ = self.extract_all_min_mdl()
        roots = sorted(rc for rc in best_expr.keys() if self.find(rc) == rc)
        evals: Dict[int, np.ndarray] = {}
        for rc in roots:
            try:
                evals[rc] = eval_expr_numpy(best_expr[rc], env_probe, A=A, A_norm=A_norm, L_norm=L_norm, W=W).ravel()
            except Exception:
                continue

        merges = 0
        rc_list = list(evals.keys())
        for i in range(len(rc_list)):
            ri = rc_list[i]
            vi = evals[ri]
            scale_i = max(float(np.std(vi)), float(np.max(np.abs(vi))), 1.0)
            for j in range(i + 1, len(rc_list)):
                rj = rc_list[j]
                if self.find(ri) == self.find(rj):
                    continue
                vj = evals[rj]
                rmse = float(np.sqrt(np.mean((vi - vj) ** 2)))
                if rmse <= tol_rmse * scale_i:
                    if self.union(ri, rj):
                        merges += 1
        if merges > 0:
            self.rebuild()
            self.saturate(max_iters=6)
        return merges


def compile_and_compress_expr(
    expr: Expr,
    *,
    env_probe: Optional[Dict[str, np.ndarray]] = None,
    library_hints: Optional[Sequence[Expr]] = None,
    A: Optional[np.ndarray] = None,
    A_norm: Optional[np.ndarray] = None,
    L_norm: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
) -> Tuple[Expr, Dict[str, Any]]:
    """Compile any `Expr` through E-Graph algebraic saturation + optional FHS semantic merging."""
    eg = EGraph()
    root = eg.add_expr(expr)
    if library_hints:
        for h in library_hints:
            eg.add_expr(h)
    alg_merges = eg.saturate(max_iters=12)
    sem_merges = 0
    if env_probe is not None:
        sem_merges = eg.merge_fhs_semantic_equivalences(env_probe, A=A, A_norm=A_norm, L_norm=L_norm, W=W)
    out = eg.extract(root)
    stats = {
        "orig_desc": expr.describe(),
        "opt_desc": out.describe(),
        "orig_bits": round(expr.mdl_bits(), 2),
        "opt_bits": round(out.mdl_bits(), 2),
        "bits_saved": round(expr.mdl_bits() - out.mdl_bits(), 2),
        "orig_flops": expr.flops(),
        "opt_flops": out.flops(),
        "alg_merges": alg_merges,
        "sem_merges": sem_merges,
    }
    return out, stats
