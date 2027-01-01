"""
rsgl_v04_egraph.py
RSGL v0.4 — Real Union-Find E-Graph Equality Saturation with Bidirectional AC Rules & Min-Cost Extraction!

Directly addresses `STRONG_MODEL_MARKER [V3_M2_EGRAPH_AC]` from v0.3:
  Unlike directional terminating rewrites (`rsgl_v03_rewrite.py`), a union-find E-Graph stores ALL
  equivalent forms simultaneously in congruence-closed equivalence classes (`EClass`), supports
  BIDIRECTIONAL associative-commutative (AC) rules without infinite loops:
    - `add(a, b) <-> add(b, a)`                        (Commutativity!)
    - `mul(a, b) <-> mul(b, a)`                        (Commutativity!)
    - `add(add(a, b), c) <-> add(a, add(b, c))`        (Associativity!)
    - `deg_scale(nbr_mean(e)) <-> nbr_sum(e)`          (Bidirectional degree identity!)
    - `deg_inv(nbr_sum(e)) <-> nbr_mean(e)`            (Bidirectional degree identity!)
    - `deg_inv(deg_scale(e)) <-> e`, `deg_scale(deg_inv(e)) <-> e`
    - `curl_cycle(grad_edge(e)) <-> ZeroHolonomy`      (Exact discrete Hodge d^2 = 0, Lean Thm 49!)
    - `holonomy_to_scalar(ZeroHolonomy) <-> ZeroScalar`
    - `add(e, ZeroScalar) <-> e`, `sub(e, e) <-> ZeroScalar`
    - `abs_x(abs_x(e)) <-> abs_x(e)`, `abs_x(sq(e)) <-> sq(e)`, `id(e) <-> e`
    - `ShadowInject(alpha=0, base, _) <-> base`
  and extracts the provably MINIMUM field-op cost program from each e-class (Lean Thms 51–52!).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

V02_DIR = Path(__file__).resolve().parent.parent / "rsgl_v02"
V03_DIR = Path(__file__).resolve().parent.parent / "rsgl_v03"
for d in (V02_DIR, V03_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from rsgl_v02_lang import (
    BinaryOp,
    Expr,
    GType,
    InputField,
    ShadowInject,
    TypedGraph,
    UnaryOp,
    VarRef,
)
from rsgl_v03_rewrite import ConstZero, eval_expr_with_constzero


# Exact runtime field-op cost per ENode operator (used by min-cost extraction!)
ENODE_OP_COST: Dict[str, int] = {
    "Input": 0,
    "Var": 0,
    "Zero": 0,
    "id": 1,
    "nbr_sum": 1,
    "nbr_mean": 1,
    "nbr_max": 1,
    "nbr_diff": 1,
    "sq": 1,
    "abs_x": 1,
    "tanh_x": 1,
    "sin_x": 1,
    "deg_scale": 1,
    "deg_inv": 1,
    "grad_edge": 2,
    "div_edge": 2,
    "curl_cycle": 3,
    "holonomy_to_scalar": 1,
    "add": 1,
    "sub": 1,
    "mul": 1,
    "ShadowZero": 2,
}


@dataclass(frozen=True)
class ENode:
    """Canonicalized E-Graph node: `(op, children_eclass_ids)`."""
    op: str
    children: Tuple[int, ...] = ()
    payload: str = ""


class EGraph:
    """Union-Find E-Graph with congruence-closure rebuild, bounded AC equality saturation,
    and dynamic-programming minimum-cost extraction (Lean Thms 51–52)."""

    def __init__(self) -> None:
        self.parent: List[int] = []
        self.classes: Dict[int, Set[ENode]] = {}
        self.hashcons: Dict[ENode, int] = {}

    def find(self, cid: int) -> int:
        while self.parent[cid] != cid:
            self.parent[cid] = self.parent[self.parent[cid]]
            cid = self.parent[cid]
        return cid

    def canonicalize(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children), node.payload)

    def add_node(self, node: ENode) -> int:
        cnode = self.canonicalize(node)
        if cnode in self.hashcons:
            return self.find(self.hashcons[cnode])
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes[cid] = {cnode}
        self.hashcons[cnode] = cid
        return cid

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if len(self.classes[ra]) < len(self.classes[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.classes[ra].update(self.classes.pop(rb))
        return ra

    def rebuild(self) -> None:
        """Restore hashcons & congruence-closure invariant after unions."""
        changed = True
        while changed:
            changed = False
            new_hc: Dict[ENode, int] = {}
            merges: List[Tuple[int, int]] = []
            for cid in list(self.classes.keys()):
                root = self.find(cid)
                if root != cid:
                    continue
                new_nodes: Set[ENode] = set()
                for n in list(self.classes[root]):
                    cn = self.canonicalize(n)
                    new_nodes.add(cn)
                    if cn in new_hc:
                        other = self.find(new_hc[cn])
                        if other != root:
                            merges.append((root, other))
                    else:
                        new_hc[cn] = root
                self.classes[root] = new_nodes
            self.hashcons = new_hc
            for u, v in merges:
                if self.find(u) != self.find(v):
                    self.union(u, v)
                    changed = True

    def add_expr(self, expr: Expr) -> int:
        if isinstance(expr, InputField):
            return self.add_node(ENode("Input", (), expr.name))
        if isinstance(expr, VarRef):
            return self.add_node(ENode("Var", (), expr.name))
        if isinstance(expr, ConstZero):
            return self.add_node(ENode("Zero", (), expr.gtype.value))
        if isinstance(expr, UnaryOp):
            cid = self.add_expr(expr.arg)
            return self.add_node(ENode(expr.op, (cid,)))
        if isinstance(expr, BinaryOp):
            lid = self.add_expr(expr.left)
            rid = self.add_expr(expr.right)
            return self.add_node(ENode(expr.op, (lid, rid)))
        if isinstance(expr, ShadowInject) and expr.mode == "adaptable_residual" and abs(expr.gate_alpha) < 1e-12:
            bid = self.add_expr(expr.base_expr)
            iid = self.add_expr(expr.inject_expr)
            return self.add_node(ENode("ShadowZero", (bid, iid)))
        raise ValueError(f"Unsupported EGraph expr: {type(expr).__name__}")

    def saturate(self, max_iters: int = 8, max_nodes: int = 2500) -> int:
        """Run bounded equality saturation over bidirectional AC + algebraic + Hodge graph rules."""
        iters_done = 0
        for it in range(1, max_iters + 1):
            iters_done = it
            if len(self.hashcons) >= max_nodes:
                break
            unions: List[Tuple[int, int]] = []
            snapshot = [(cid, list(nodes)) for cid, nodes in self.classes.items() if self.find(cid) == cid]

            for cid, nodes in snapshot:
                for n in nodes:
                    # 1. Bidirectional AC Commutativity: add(a,b) <-> add(b,a), mul(a,b) <-> mul(b,a)
                    if n.op in ("add", "mul"):
                        a, b = n.children
                        if a != b:
                            sw = self.add_node(ENode(n.op, (b, a)))
                            unions.append((cid, sw))
                    # 2. Associativity for add: add(add(a, b), c) <-> add(a, add(b, c))
                    if n.op == "add":
                        a, b = n.children
                        for na in list(self.classes.get(self.find(a), ())):
                            if na.op == "add":
                                x1, x2 = na.children
                                rhs = self.add_node(ENode("add", (x1, self.add_node(ENode("add", (x2, b))))))
                                unions.append((cid, rhs))
                        # Additive zero identity: add(e, Zero) <-> e
                        for nb in list(self.classes.get(self.find(b), ())):
                            if nb.op == "Zero":
                                unions.append((cid, a))
                        for na in list(self.classes.get(self.find(a), ())):
                            if na.op == "Zero":
                                unions.append((cid, b))
                    # 3. Self-subtraction: sub(e, e) -> Zero(NodeScalar)
                    if n.op == "sub" and self.find(n.children[0]) == self.find(n.children[1]):
                        z = self.add_node(ENode("Zero", (), GType.NODE_SCALAR.value))
                        unions.append((cid, z))
                    # 4. Dead zero-gate ShadowInject -> base
                    if n.op == "ShadowZero":
                        unions.append((cid, n.children[0]))
                    # 5. Identity elimination: id(e) -> e
                    if n.op == "id":
                        unions.append((cid, n.children[0]))
                    # 6. Unary algebraic & Hodge rules (inspecting child e-class!)
                    if len(n.children) == 1:
                        ch_root = self.find(n.children[0])
                        ch_nodes = list(self.classes.get(ch_root, ()))
                        if n.op == "curl_cycle":
                            for cn in ch_nodes:
                                if cn.op == "grad_edge":
                                    zh = self.add_node(ENode("Zero", (), GType.CYCLE_HOLONOMY.value))
                                    unions.append((cid, zh))
                        elif n.op == "holonomy_to_scalar":
                            for cn in ch_nodes:
                                if cn.op == "Zero" and cn.payload == GType.CYCLE_HOLONOMY.value:
                                    zs = self.add_node(ENode("Zero", (), GType.NODE_SCALAR.value))
                                    unions.append((cid, zs))
                        elif n.op == "abs_x":
                            for cn in ch_nodes:
                                if cn.op in ("abs_x", "sq"):
                                    unions.append((cid, ch_root))
                        elif n.op == "deg_scale":
                            for cn in ch_nodes:
                                if cn.op == "nbr_mean":
                                    unions.append((cid, self.add_node(ENode("nbr_sum", cn.children))))
                                elif cn.op == "deg_inv":
                                    unions.append((cid, cn.children[0]))
                        elif n.op == "deg_inv":
                            for cn in ch_nodes:
                                if cn.op == "nbr_sum":
                                    unions.append((cid, self.add_node(ENode("nbr_mean", cn.children))))
                                elif cn.op == "deg_scale":
                                    unions.append((cid, cn.children[0]))

            merged_any = False
            for u, v in unions:
                if self.find(u) != self.find(v):
                    self.union(u, v)
                    merged_any = True
            self.rebuild()
            if not merged_any:
                break
        return iters_done

    def extract_min_cost(self, root_id: int) -> Tuple[Expr, int]:
        """Fixed-point bottom-up minimum field-op cost extraction (guaranteed optimal, Lean Thm 52!)."""
        best_cost: Dict[int, int] = {}
        best_node: Dict[int, ENode] = {}

        # Bellman-Ford style relaxation over e-classes (handles cyclic e-graphs cleanly!)
        for _ in range(len(self.parent) + 2):
            changed = False
            for cid, nodes in self.classes.items():
                root = self.find(cid)
                if root != cid:
                    continue
                for n in nodes:
                    if all(self.find(c) in best_cost for c in n.children):
                        c_val = ENODE_OP_COST.get(n.op, 1) + sum(best_cost[self.find(c)] for c in n.children)
                        if root not in best_cost or c_val < best_cost[root]:
                            best_cost[root] = c_val
                            best_node[root] = n
                            changed = True
            if not changed:
                break

        def _build(cid: int) -> Expr:
            r = self.find(cid)
            n = best_node[r]
            if n.op == "Input":
                return InputField(n.payload)
            if n.op == "Var":
                return VarRef(n.payload)
            if n.op == "Zero":
                return ConstZero(GType(n.payload))
            if n.op in ("add", "sub", "mul"):
                return BinaryOp(n.op, _build(n.children[0]), _build(n.children[1]))
            if n.op == "ShadowZero":
                return _build(n.children[0])
            return UnaryOp(n.op, _build(n.children[0]))

        r0 = self.find(root_id)
        return _build(r0), best_cost[r0]


def expr_op_cost(expr: Expr) -> int:
    if isinstance(expr, (InputField, VarRef, ConstZero)):
        return 0
    if isinstance(expr, UnaryOp):
        return ENODE_OP_COST.get(expr.op, 1) + expr_op_cost(expr.arg)
    if isinstance(expr, BinaryOp):
        return ENODE_OP_COST.get(expr.op, 1) + expr_op_cost(expr.left) + expr_op_cost(expr.right)
    if isinstance(expr, ShadowInject):
        return 2 + expr_op_cost(expr.base_expr) + expr_op_cost(expr.inject_expr)
    return 1


def run_egraph_ac_benchmark(seed: int = 7070) -> Dict[str, Any]:
    """Verify:
      (1) E-graph AC saturation collapses bloated algebraic + Hodge expressions to minimal cost
          with exact numerical semantic preservation (< 1e-12);
      (2) Bidirectional AC commutativity merges `add(sq(x), nbr_sum(x))` and `add(nbr_sum(x), sq(x))`
          into the EXACT same e-class (and associativity merges `add(add(a,b),c)` with `add(a,add(b,c))`);
      (3) Measures binary+unary AC candidate deduplication over a depth-2 binary/unary search pool!"""
    import numpy as np
    rng = np.random.default_rng(seed)
    V = 16
    A = np.zeros((V, V), dtype=np.float64)
    for i in range(V):
        A[i, (i + 1) % V] = A[(i + 1) % V, i] = 1.0
        A[i, (i + 2) % V] = A[(i + 2) % V, i] = 1.0
    A[0, 3:9] = A[3:9, 0] = 1.0
    g = TypedGraph(A=A, x=rng.normal(size=V), y=np.zeros(V))
    x = InputField("x")

    # Test 1: Bloated redundant expression with Hodge zero + deg_scale(nbr_mean) + dead ShadowInject!
    bloated = BinaryOp(
        "add",
        UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", UnaryOp("grad_edge", x))),
        ShadowInject(
            "s1",
            UnaryOp("deg_scale", UnaryOp("nbr_mean", UnaryOp("abs_x", UnaryOp("sq", x)))),
            UnaryOp("nbr_diff", x),
            mode="adaptable_residual",
            gate_alpha=0.0,
        ),
    )
    eg = EGraph()
    rid = eg.add_expr(bloated)
    iters = eg.saturate()
    opt_expr, opt_cost = eg.extract_min_cost(rid)
    orig_cost = expr_op_cost(bloated)
    sem_err = float(np.max(np.abs(eval_expr_with_constzero(bloated, g) - eval_expr_with_constzero(opt_expr, g))))

    # Test 2: Bidirectional AC equivalence check!
    eg2 = EGraph()
    e_comm1 = BinaryOp("add", UnaryOp("sq", x), UnaryOp("nbr_sum", x))
    e_comm2 = BinaryOp("add", UnaryOp("deg_scale", UnaryOp("nbr_mean", x)), UnaryOp("abs_x", UnaryOp("sq", x)))
    e_assoc1 = BinaryOp("add", BinaryOp("add", x, UnaryOp("sq", x)), UnaryOp("nbr_sum", x))
    e_assoc2 = BinaryOp("add", x, BinaryOp("add", UnaryOp("nbr_sum", x), UnaryOp("sq", x)))
    id_c1, id_c2 = eg2.add_expr(e_comm1), eg2.add_expr(e_comm2)
    id_a1, id_a2 = eg2.add_expr(e_assoc1), eg2.add_expr(e_assoc2)
    eg2.saturate()
    ac_comm_merged = (eg2.find(id_c1) == eg2.find(id_c2))
    ac_assoc_merged = (eg2.find(id_a1) == eg2.find(id_a2))

    # Test 3: AC search-pool deduplication over all binary (`add`, `mul`) combinations of 7 unary terms!
    base_terms = [
        x,
        UnaryOp("nbr_sum", x),
        UnaryOp("nbr_mean", x),
        UnaryOp("deg_scale", UnaryOp("nbr_mean", x)),
        UnaryOp("sq", x),
        UnaryOp("abs_x", UnaryOp("sq", x)),
        UnaryOp("nbr_diff", x),
    ]
    eg3 = EGraph()
    raw_ids = []
    for op in ("add", "mul"):
        for t1 in base_terms:
            for t2 in base_terms:
                raw_ids.append(eg3.add_expr(BinaryOp(op, t1, t2)))
    eg3.saturate()
    uniq_eclasses = {eg3.find(i) for i in raw_ids}
    dedup_pct = 100.0 * (len(raw_ids) - len(uniq_eclasses)) / max(len(raw_ids), 1)

    return {
        "bloated_orig_cost": orig_cost,
        "extracted_opt_cost": opt_cost,
        "cost_reduction_ratio": round(float(orig_cost) / max(opt_cost, 1), 2),
        "extracted_expr": str(opt_expr),
        "semantic_err": sem_err,
        "saturation_iters": iters,
        "ac_commutativity_and_algebra_merged": ac_comm_merged,
        "ac_associativity_and_comm_merged": ac_assoc_merged,
        "ac_pool_raw": len(raw_ids),
        "ac_pool_unique_eclasses": len(uniq_eclasses),
        "ac_pool_dedup_pct": round(dedup_pct, 2),
    }
