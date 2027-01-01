"""Recursively Self-Abstracting, Reversible Graph Programming Language (`graph_lang.py`).

Core Invariant:
  Every computational graph (`GraphProgram`, a typed DAG of nodes) can be promoted into a
  first-class reusable primitive (`GraphPrimitive`) in the live `LanguageLibrary`—and any
  higher-level `GraphProgram` can invoke that `GraphPrimitive` as a single atomic node,
  recursively (Level 0 -> Level 1 -> Level 2 -> Level 3...) and reversibly:
    - `inline_expand(prog, lib)` deterministically expands every promoted primitive down to
      pure Level-0 base ops, producing bit-for-bit identical numerical outputs.
    - `lib.demote(name)` reversibly removes a primitive (auto-inlining any archived program
      referencing it) if a better library replaces it or transfer fails.
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ==============================================================================
# Level-0 Elementary Ops (Domain-Independent Graph + Tensor Primitives)
# ==============================================================================
BASE_OPS: Dict[str, Dict[str, Any]] = {
    # Arity 0 (formal inputs / graph channels)
    "ARG":      {"arity": 0, "bits": 2.0, "kind": "input"},
    # Arity 1 (graph neighborhood & pointwise unary ops)
    "NBR_SUM":  {"arity": 1, "bits": 3.5, "kind": "graph"},
    "NBR_MEAN": {"arity": 1, "bits": 3.5, "kind": "graph"},
    "NBR_MAX":  {"arity": 1, "bits": 4.0, "kind": "graph"},
    "ABS":      {"arity": 1, "bits": 3.0, "kind": "pointwise"},
    "SQ":       {"arity": 1, "bits": 3.0, "kind": "pointwise"},
    "NEG":      {"arity": 1, "bits": 2.5, "kind": "pointwise"},
    "RELU":     {"arity": 1, "bits": 3.0, "kind": "pointwise"},
    "STEP":     {"arity": 1, "bits": 3.5, "kind": "pointwise"},
    "TANH":     {"arity": 1, "bits": 3.5, "kind": "pointwise"},
    # Arity 2 (pointwise binary & gated graph ops)
    "ADD":      {"arity": 2, "bits": 3.0, "kind": "pointwise"},
    "SUB":      {"arity": 2, "bits": 3.0, "kind": "pointwise"},
    "MUL":      {"arity": 2, "bits": 3.5, "kind": "pointwise"},
    "MASK":     {"arity": 2, "bits": 3.5, "kind": "pointwise"},
}

COMMUTATIVE_OPS = frozenset({"ADD", "MUL"})


@dataclass(frozen=True)
class GraphNode:
    """Single node inside a `GraphProgram` DAG.

    - `op`: either a key in `BASE_OPS` (Level 0) or the name of a promoted `GraphPrimitive`
      (Level >= 1) in a `LanguageLibrary`!
    - `inputs`: tuple of earlier node indices in the same `GraphProgram`.
    - `arg_idx`: channel/port index when `op == "ARG"`.
    - `param`: optional GPU-leashed continuous scalar parameter (e.g., threshold `theta`
      for `STEP` or for a promoted `STEP`-containing primitive; Wall 3!).
    """

    op: str
    inputs: Tuple[int, ...] = ()
    arg_idx: int = 0
    param: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"op": self.op, "inputs": list(self.inputs), "arg_idx": int(self.arg_idx)}
        if self.param is not None:
            d["param"] = round(float(self.param), 4)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphNode":
        pv = d.get("param", None)
        return cls(
            op=str(d["op"]),
            inputs=tuple(int(i) for i in d.get("inputs", ())),
            arg_idx=int(d.get("arg_idx", 0)),
            param=None if pv is None else float(pv),
        )


@dataclass(frozen=True)
class GraphProgram:
    """Immutable DAG representing either a task program or the body of a promoted `GraphPrimitive`.

    The final node `nodes[-1]` is the program's primary output (programs may also be combined
    as a sparse linear/ridge readout of multiple `GraphProgram` terms in a `MultiTermGraphModel`).
    """

    nodes: Tuple[GraphNode, ...]
    arity: int = 3  # number of formal input channels/ports

    @property
    def output_idx(self) -> int:
        return len(self.nodes) - 1

    def to_expr(self) -> str:
        """Human-readable functional S-expression / call tree."""
        cache: Dict[int, str] = {}
        for i, nd in enumerate(self.nodes):
            if nd.op == "ARG":
                cache[i] = f"x{nd.arg_idx}"
            else:
                args = ", ".join(cache[j] for j in nd.inputs)
                ptag = f"[{nd.param:.2f}]" if nd.param is not None else ""
                cache[i] = f"{nd.op}{ptag}({args})"
        return cache[self.output_idx] if self.nodes else "0"

    def canonical_key(self) -> str:
        """Canonical structural key (commutativity-normalized) for exact deduplication."""
        cache: Dict[int, str] = {}
        for i, nd in enumerate(self.nodes):
            if nd.op == "ARG":
                cache[i] = f"ARG({nd.arg_idx})"
            else:
                a_strs = [cache[j] for j in nd.inputs]
                if nd.op in COMMUTATIVE_OPS and len(a_strs) == 2:
                    a_strs.sort()
                ptag = f"[{nd.param:.3f}]" if nd.param is not None else ""
                cache[i] = f"{nd.op}{ptag}({','.join(a_strs)})"
        return cache[self.output_idx] if self.nodes else "EMPTY"

    def structural_hash(self) -> str:
        return hashlib.sha256(self.canonical_key().encode("utf-8")).hexdigest()[:16]

    def op_count(self) -> int:
        """Number of non-ARG computational nodes."""
        return sum(1 for nd in self.nodes if nd.op != "ARG")

    def n_leashed_params(self) -> int:
        """Count distinct shared continuous leashed parameters attached to this program."""
        return len({round(float(nd.param), 4) for nd in self.nodes if nd.param is not None})

    def used_ops(self) -> List[str]:
        return [nd.op for nd in self.nodes if nd.op != "ARG"]

    def used_arg_indices(self) -> Tuple[int, ...]:
        return tuple(sorted({nd.arg_idx for nd in self.nodes if nd.op == "ARG"}))

    def to_dict(self) -> Dict[str, Any]:
        return {"arity": int(self.arity), "nodes": [n.to_dict() for n in self.nodes], "expr": self.to_expr()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphProgram":
        return cls(nodes=tuple(GraphNode.from_dict(x) for x in d["nodes"]), arity=int(d.get("arity", 3)))


def prune_dead_nodes(prog: GraphProgram) -> GraphProgram:
    """Keep only nodes reachable from `prog.output_idx`, preserving topological order."""
    if not prog.nodes:
        return prog
    keep = set()
    stack = [prog.output_idx]
    while stack:
        u = stack.pop()
        if u in keep:
            continue
        keep.add(u)
        for v in prog.nodes[u].inputs:
            stack.append(v)
    ordered = sorted(keep)
    remap = {old: new for new, old in enumerate(ordered)}
    new_nodes: List[GraphNode] = []
    for old in ordered:
        nd = prog.nodes[old]
        new_nodes.append(
            GraphNode(op=nd.op, inputs=tuple(remap[v] for v in nd.inputs), arg_idx=nd.arg_idx, param=nd.param)
        )
    return GraphProgram(nodes=tuple(new_nodes), arity=prog.arity)


def with_leashed_param(prog: GraphProgram, theta: float) -> GraphProgram:
    """Return a copy of `prog` binding one shared continuous scalar parameter `theta` onto
    every `STEP` or promoted-primitive call node inside `prog` (so recursive compositions
    like `P1_1(P1_1(x0, x2), x2)` and `P2_6(x0, x2)` share one unified threshold leash!)."""
    if not prog.nodes:
        return prog
    t_val = round(float(theta), 3)
    new_nodes: List[GraphNode] = []
    for nd in prog.nodes:
        if nd.op == "STEP" or nd.op not in BASE_OPS:
            new_nodes.append(GraphNode(op=nd.op, inputs=nd.inputs, arg_idx=nd.arg_idx, param=t_val))
        else:
            new_nodes.append(nd)
    return GraphProgram(nodes=tuple(new_nodes), arity=prog.arity)


@dataclass
class GraphPrimitive:
    """A promoted computational graph packaged as a first-class reusable primitive in the language."""

    name: str
    body: GraphProgram                  # Formal inputs are ARG(0), ..., ARG(arity-1)
    arity: int
    level: int                          # 1 + max level of ops inside `body`
    call_bits: float                    # Code length to invoke this primitive (cheaper than spelling out `body`!)
    definition_bits: float              # MDL cost to define `body` in the library
    origin_tasks: List[str] = field(default_factory=list)
    uses_graph_op: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arity": int(self.arity),
            "level": int(self.level),
            "call_bits": round(float(self.call_bits), 4),
            "definition_bits": round(float(self.definition_bits), 4),
            "body_expr": self.body.to_expr(),
            "body": self.body.to_dict(),
            "origin_tasks": list(self.origin_tasks),
            "uses_graph_op": bool(self.uses_graph_op),
            "metadata": dict(self.metadata),
        }


class LanguageLibrary:
    """Live, recursively self-abstracting, strictly reversible graph language library.

    Starts with Level-0 `BASE_OPS` and allows promoting any `GraphProgram` into a reusable
    Level-`L` `GraphPrimitive` (where `L = 1 + max_child_level`), recursively and reversibly.
    """

    def __init__(self) -> None:
        self.primitives: Dict[str, GraphPrimitive] = {}
        self.history: List[Dict[str, Any]] = []
        self._checkpoints: Dict[str, Dict[str, GraphPrimitive]] = {}

    def clone(self) -> "LanguageLibrary":
        lib = LanguageLibrary()
        lib.primitives = copy.deepcopy(self.primitives)
        lib.history = copy.deepcopy(self.history)
        return lib

    def checkpoint(self, label: str) -> None:
        self._checkpoints[label] = copy.deepcopy(self.primitives)

    def rollback(self, label: str) -> None:
        if label not in self._checkpoints:
            raise KeyError(f"Unknown checkpoint {label!r}")
        self.primitives = copy.deepcopy(self._checkpoints[label])
        self.history.append({"event": "rollback", "label": label, "n_primitives": len(self.primitives)})

    def all_op_names(self) -> List[str]:
        return [k for k in BASE_OPS.keys() if k != "ARG"] + list(self.primitives.keys())

    def op_arity(self, op: str) -> int:
        if op in BASE_OPS:
            return int(BASE_OPS[op]["arity"])
        if op in self.primitives:
            return int(self.primitives[op].arity)
        raise KeyError(f"Unknown op={op!r}")

    def op_level(self, op: str) -> int:
        if op in BASE_OPS:
            return 0
        if op in self.primitives:
            return int(self.primitives[op].level)
        raise KeyError(f"Unknown op={op!r}")

    def op_call_bits(self, op: str) -> float:
        if op in BASE_OPS:
            return float(BASE_OPS[op]["bits"])
        if op in self.primitives:
            return float(self.primitives[op].call_bits)
        raise KeyError(f"Unknown op={op!r}")

    def op_uses_graph(self, op: str) -> bool:
        if op in BASE_OPS:
            return BASE_OPS[op]["kind"] == "graph"
        if op in self.primitives:
            return bool(self.primitives[op].uses_graph_op)
        return False

    def program_uses_graph(self, prog: GraphProgram) -> bool:
        return any(self.op_uses_graph(nd.op) for nd in prog.nodes if nd.op != "ARG")

    def program_code_bits(self, prog: GraphProgram) -> float:
        """Exact structural description length (bits) of `prog` expressed in the current language."""
        vocab_size = max(2, len(BASE_OPS) - 1 + len(self.primitives))
        op_index_bits = math.log2(vocab_size)
        total = 0.0
        for nd in prog.nodes:
            if nd.op == "ARG":
                total += 1.5
            else:
                # Invoking a promoted primitive costs only 1 op-index + arg wiring (far shorter than inlining!)
                total += 0.5 * self.op_call_bits(nd.op) + 0.5 * op_index_bits + 0.75 * len(nd.inputs)
                if nd.param is not None:
                    # Explicit continuous-parameter quantization tax (Wall 3 MDL discipline)
                    total += 5.0
        return float(total)

    def program_has_step(self, prog: GraphProgram) -> bool:
        """Return True iff the Level-0 expansion of `prog` contains at least one `STEP` gate."""
        return any(nd.op == "STEP" for nd in self.inline_expand(prog).nodes)

    def library_definition_bits(self) -> float:
        return float(sum(p.definition_bits for p in self.primitives.values()))

    def max_level(self) -> int:
        return max((p.level for p in self.primitives.values()), default=0)

    def inline_expand(self, prog: GraphProgram, *, max_depth: int = 8) -> GraphProgram:
        """Recursively expand ALL promoted `GraphPrimitive` calls down to pure Level-0 `BASE_OPS`.

        Guarantees exact semantic equivalence (bit-for-bit identical evaluation) and strict reversibility!
        If a promoted primitive call node carries a leashed continuous parameter `nd.param`,
        it propagates into every `STEP` (and nested promoted macro!) inside `prim.body`.
        """
        cur = prune_dead_nodes(prog)
        for _ in range(max_depth):
            has_macro = any(nd.op in self.primitives for nd in cur.nodes)
            if not has_macro:
                return cur
            new_nodes: List[GraphNode] = []
            node_map: Dict[int, int] = {}
            for idx, nd in enumerate(cur.nodes):
                if nd.op not in self.primitives:
                    mapped_in = tuple(node_map[j] for j in nd.inputs)
                    node_map[idx] = len(new_nodes)
                    new_nodes.append(GraphNode(op=nd.op, inputs=mapped_in, arg_idx=nd.arg_idx, param=nd.param))
                else:
                    prim = self.primitives[nd.op]
                    caller_args = [node_map[j] for j in nd.inputs]
                    body_map: Dict[int, int] = {}
                    for b_idx, b_nd in enumerate(prim.body.nodes):
                        if b_nd.op == "ARG":
                            body_map[b_idx] = caller_args[b_nd.arg_idx]
                        else:
                            b_in = tuple(body_map[j] for j in b_nd.inputs)
                            body_map[b_idx] = len(new_nodes)
                            eff_param = b_nd.param
                            if nd.param is not None and (b_nd.op == "STEP" or b_nd.op in self.primitives):
                                eff_param = nd.param
                            new_nodes.append(GraphNode(op=b_nd.op, inputs=b_in, arg_idx=b_nd.arg_idx, param=eff_param))
                    node_map[idx] = body_map[prim.body.output_idx]
            cur = prune_dead_nodes(GraphProgram(nodes=tuple(new_nodes), arity=prog.arity))
        return cur

    def canonical_level0_key(self, prog: GraphProgram) -> str:
        """Canonical structural key after full Level-0 expansion (detects semantically identical macros!)."""
        return self.inline_expand(prog).canonical_key()

    def promote(
        self,
        body: GraphProgram,
        *,
        name: Optional[str] = None,
        origin_tasks: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphPrimitive:
        """Promote a `GraphProgram` into a reusable first-class `GraphPrimitive` (recursively!)."""
        clean_body, arity = canonicalize_to_formal_args(body)
        if clean_body.op_count() < 2:
            raise ValueError("Refusing to promote trivial <2-op subgraph")
        # Prevent duplicate promotion of an already-equivalent Level-0 graph
        l0_key = self.canonical_level0_key(clean_body)
        for existing in self.primitives.values():
            if self.canonical_level0_key(existing.body) == l0_key:
                return existing

        lvl = 1 + max((self.op_level(nd.op) for nd in clean_body.nodes if nd.op != "ARG"), default=0)
        def_bits = self.program_code_bits(clean_body) + 2.0
        # Calling a promoted primitive costs a single compact symbol (~3.5 bits)
        call_bits = 3.5 + 0.25 * lvl
        if name is None:
            idx_num = len(self.primitives) + 1
            name = f"P{lvl}_{idx_num}"
        prim = GraphPrimitive(
            name=name,
            body=clean_body,
            arity=arity,
            level=lvl,
            call_bits=call_bits,
            definition_bits=def_bits,
            origin_tasks=list(origin_tasks or ()),
            uses_graph_op=self.program_uses_graph(clean_body),
            metadata=dict(metadata or {}),
        )
        self.primitives[name] = prim
        self.history.append({
            "event": "promote",
            "name": name,
            "level": lvl,
            "arity": arity,
            "expr": clean_body.to_expr(),
            "level0_expr": self.inline_expand(clean_body).to_expr(),
            "definition_bits": round(def_bits, 3),
        })
        return prim

    def demote(self, name: str, *, archived_programs: Optional[List[GraphProgram]] = None) -> List[GraphProgram]:
        """Reversibly remove `name` from the library, auto-inlining any primitive or program calling it."""
        if name not in self.primitives:
            return list(archived_programs or ())
        target_prim = self.primitives[name]

        def _inline_single(prog: GraphProgram) -> GraphProgram:
            if not any(nd.op == name for nd in prog.nodes):
                return prog
            new_nodes: List[GraphNode] = []
            node_map: Dict[int, int] = {}
            for idx, nd in enumerate(prog.nodes):
                if nd.op != name:
                    node_map[idx] = len(new_nodes)
                    new_nodes.append(GraphNode(op=nd.op, inputs=tuple(node_map[j] for j in nd.inputs), arg_idx=nd.arg_idx))
                else:
                    caller_args = [node_map[j] for j in nd.inputs]
                    b_map: Dict[int, int] = {}
                    for b_i, b_nd in enumerate(target_prim.body.nodes):
                        if b_nd.op == "ARG":
                            b_map[b_i] = caller_args[b_nd.arg_idx]
                        else:
                            b_map[b_i] = len(new_nodes)
                            new_nodes.append(GraphNode(op=b_nd.op, inputs=tuple(b_map[j] for j in b_nd.inputs), arg_idx=b_nd.arg_idx))
                    node_map[idx] = b_map[target_prim.body.output_idx]
            return prune_dead_nodes(GraphProgram(nodes=tuple(new_nodes), arity=prog.arity))

        # Inline inside any higher-level primitives that called `name`
        for pname, prim in list(self.primitives.items()):
            if pname != name and any(nd.op == name for nd in prim.body.nodes):
                prim.body = _inline_single(prim.body)

        del self.primitives[name]
        self.history.append({"event": "demote", "name": name, "n_primitives": len(self.primitives)})
        updated = [_inline_single(p) for p in (archived_programs or ())]
        return updated


# ==============================================================================
# Subgraph Extraction & Rewrite Helpers (For Cross-Task Language Self-Abstraction)
# ==============================================================================
def canonicalize_to_formal_args(prog: GraphProgram) -> Tuple[GraphProgram, int]:
    """Renumber ARG nodes in first-appearance order `0, 1, ..., arity-1`."""
    p = prune_dead_nodes(prog)
    arg_map: Dict[int, int] = {}
    new_nodes: List[GraphNode] = []
    for nd in p.nodes:
        if nd.op == "ARG":
            if nd.arg_idx not in arg_map:
                arg_map[nd.arg_idx] = len(arg_map)
            new_nodes.append(GraphNode(op="ARG", inputs=(), arg_idx=arg_map[nd.arg_idx]))
        else:
            new_nodes.append(nd)
    arity = max(1, len(arg_map))
    return GraphProgram(nodes=tuple(new_nodes), arity=arity), arity


def extract_candidate_subgraphs(
    prog: GraphProgram,
    *,
    min_ops: int = 2,
    max_ops: int = 6,
    max_arity: int = 2,
) -> List[GraphProgram]:
    """Extract all rooted contiguous subgraphs (both full subtrees AND cut subgraphs with
    formal input arguments!) from `prog` as candidate reusable language primitives."""
    p = prune_dead_nodes(prog)
    n = len(p.nodes)
    found: Dict[str, GraphProgram] = {}

    def _add_cand(sub_prog: GraphProgram) -> None:
        clean, ar = canonicalize_to_formal_args(sub_prog)
        oc = clean.op_count()
        if min_ops <= oc <= max_ops and 1 <= ar <= max_arity:
            k = clean.canonical_key()
            if k not in found:
                found[k] = clean

    # 1. Every rooted subtree at internal node `root`
    for root in range(n):
        if p.nodes[root].op == "ARG":
            continue
        # Subtree rooted at `root`
        sub_p = prune_dead_nodes(GraphProgram(nodes=p.nodes[: root + 1], arity=p.arity))
        _add_cand(sub_p)

        # 2. Parameterized cut-subgraphs: replace one non-ARG child `cut` of `root` (or grandchild)
        #    with a fresh formal ARG port! This discovers unary/binary combinators like `L(u) = NBR_MEAN(u) - u`
        #    even when `u` inside `prog` was itself a complex subtree (e.g. `L(L(x0))` -> discovers `L(u)`!)
        reachable = set()
        st = [root]
        while st:
            u = st.pop()
            if u in reachable:
                continue
            reachable.add(u)
            for v in p.nodes[u].inputs:
                st.append(v)

        for cut_node in reachable:
            if cut_node == root or p.nodes[cut_node].op == "ARG":
                continue
            # Build subgraph rooted at `root` where `cut_node` becomes a formal ARG(99)
            cut_nodes: List[GraphNode] = []
            c_map: Dict[int, int] = {}
            def _emit(u: int) -> int:
                if u in c_map:
                    return c_map[u]
                if u == cut_node:
                    c_map[u] = len(cut_nodes)
                    cut_nodes.append(GraphNode(op="ARG", inputs=(), arg_idx=99))
                    return c_map[u]
                nd = p.nodes[u]
                if nd.op == "ARG":
                    c_map[u] = len(cut_nodes)
                    cut_nodes.append(nd)
                    return c_map[u]
                in_m = tuple(_emit(v) for v in nd.inputs)
                c_map[u] = len(cut_nodes)
                cut_nodes.append(GraphNode(op=nd.op, inputs=in_m, arg_idx=0))
                return c_map[u]
            _emit(root)
            _add_cand(GraphProgram(nodes=tuple(cut_nodes), arity=max_arity))

            # Also check 2-cut subgraphs (cutting two distinct non-ARG internal nodes -> binary primitive!)
            for cut2 in reachable:
                if cut2 <= cut_node or cut2 == root or p.nodes[cut2].op == "ARG":
                    continue
                cut_nodes2: List[GraphNode] = []
                c_map2: Dict[int, int] = {}
                def _emit2(u: int) -> int:
                    if u in c_map2:
                        return c_map2[u]
                    if u == cut_node:
                        c_map2[u] = len(cut_nodes2)
                        cut_nodes2.append(GraphNode(op="ARG", inputs=(), arg_idx=98))
                        return c_map2[u]
                    if u == cut2:
                        c_map2[u] = len(cut_nodes2)
                        cut_nodes2.append(GraphNode(op="ARG", inputs=(), arg_idx=99))
                        return c_map2[u]
                    nd = p.nodes[u]
                    if nd.op == "ARG":
                        c_map2[u] = len(cut_nodes2)
                        cut_nodes2.append(nd)
                        return c_map2[u]
                    in_m = tuple(_emit2(v) for v in nd.inputs)
                    c_map2[u] = len(cut_nodes2)
                    cut_nodes2.append(GraphNode(op=nd.op, inputs=in_m, arg_idx=0))
                    return c_map2[u]
                _emit2(root)
                _add_cand(GraphProgram(nodes=tuple(cut_nodes2), arity=max_arity))

    return list(found.values())


def rewrite_program_with_primitive(prog: GraphProgram, prim: GraphPrimitive) -> GraphProgram:
    """Bottom-up structural pattern matcher: replace every exact match of `prim.body` inside `prog`
    with a single node calling `prim.name`! Used to compute exact MDL compression when promoting `prim`."""
    p = prune_dead_nodes(prog)
    body = prim.body
    b_root = body.output_idx

    def _match_at(p_nodes: List[GraphNode], p_idx: int, b_idx: int, bindings: Dict[int, int]) -> bool:
        b_nd = body.nodes[b_idx]
        if b_nd.op == "ARG":
            aid = b_nd.arg_idx
            if aid in bindings:
                return _subtree_key(p_nodes, bindings[aid]) == _subtree_key(p_nodes, p_idx)
            bindings[aid] = p_idx
            return True
        p_nd = p_nodes[p_idx]
        if p_nd.op != b_nd.op or len(p_nd.inputs) != len(b_nd.inputs):
            return False
        if len(b_nd.inputs) == 1:
            return _match_at(p_nodes, p_nd.inputs[0], b_nd.inputs[0], bindings)
        if len(b_nd.inputs) == 2:
            b_copy = dict(bindings)
            if _match_at(p_nodes, p_nd.inputs[0], b_nd.inputs[0], b_copy) and _match_at(p_nodes, p_nd.inputs[1], b_nd.inputs[1], b_copy):
                bindings.clear()
                bindings.update(b_copy)
                return True
            if b_nd.op in COMMUTATIVE_OPS:
                b_copy2 = dict(bindings)
                if _match_at(p_nodes, p_nd.inputs[1], b_nd.inputs[0], b_copy2) and _match_at(p_nodes, p_nd.inputs[0], b_nd.inputs[1], b_copy2):
                    bindings.clear()
                    bindings.update(b_copy2)
                    return True
            return False
        return False

    def _subtree_key(p_nodes: List[GraphNode], idx: int) -> str:
        nd = p_nodes[idx]
        if nd.op == "ARG":
            return f"ARG({nd.arg_idx})"
        subs = [_subtree_key(p_nodes, c) for c in nd.inputs]
        if nd.op in COMMUTATIVE_OPS and len(subs) == 2:
            subs.sort()
        return f"{nd.op}({','.join(subs)})"

    nodes = list(p.nodes)
    changed = True
    while changed:
        changed = False
        for i in range(len(nodes)):
            if nodes[i].op == "ARG":
                continue
            bindings: Dict[int, int] = {}
            if _match_at(nodes, i, b_root, bindings) and len(bindings) == prim.arity:
                arg_tuple = tuple(bindings[a] for a in range(prim.arity))
                nodes[i] = GraphNode(op=prim.name, inputs=arg_tuple, arg_idx=0)
                changed = True
                break
        if changed:
            p_clean = prune_dead_nodes(GraphProgram(nodes=tuple(nodes), arity=p.arity))
            nodes = list(p_clean.nodes)
    return prune_dead_nodes(GraphProgram(nodes=tuple(nodes), arity=p.arity))


# ==============================================================================
# Program Construction Helpers
# ==============================================================================
def is_algebraically_redundant(op: str, args: Sequence[GraphProgram]) -> bool:
    """Domain-independent algebraic identity filter preventing trivial no-op wrappers
    (`NEG(NEG)`, `RELU(RELU)`, `STEP(STEP)`, `ADD(u,u)`, `SUB(u,u)`, `MUL(u,u)`, etc.)."""
    if len(args) == 1:
        u = args[0]
        u_op = u.nodes[u.output_idx].op if u.nodes else ""
        if op == "NEG" and u_op in ("NEG", "SUB"):
            return True
        if op == "ABS" and u_op in ("ABS", "SQ", "RELU", "STEP", "NEG"):
            return True
        if op == "RELU" and u_op in ("RELU", "ABS", "SQ", "STEP"):
            return True
        if op == "STEP" and u_op in ("STEP", "RELU", "TANH"):
            return True
        if op == "TANH" and u_op in ("TANH", "STEP"):
            return True
        if op == "SQ" and u_op in ("NEG", "ABS", "STEP"):
            return True
        return False
    if len(args) == 2:
        k0 = args[0].canonical_key()
        k1 = args[1].canonical_key()
        if k0 == k1 and op in ("ADD", "SUB", "MUL", "MASK"):
            return True
        u0_op = args[0].nodes[args[0].output_idx].op if args[0].nodes else ""
        u1_op = args[1].nodes[args[1].output_idx].op if args[1].nodes else ""
        if op == "MASK" and u1_op not in ("ARG", "STEP", "NBR_MAX", "MASK"):
            return True
        return False
    return False


def build_apply_op(op: str, args: Sequence[GraphProgram], arity: int = 3) -> GraphProgram:
    """Compose `op(*args)` into a single pruned `GraphProgram`."""
    new_nodes: List[GraphNode] = []
    out_indices: List[int] = []
    for a_prog in args:
        remap: Dict[int, int] = {}
        for idx, nd in enumerate(a_prog.nodes):
            if nd.op == "ARG":
                # Reuse existing ARG node if present
                existing = next((k for k, en in enumerate(new_nodes) if en.op == "ARG" and en.arg_idx == nd.arg_idx), None)
                if existing is not None:
                    remap[idx] = existing
                else:
                    remap[idx] = len(new_nodes)
                    new_nodes.append(nd)
            else:
                in_m = tuple(remap[j] for j in nd.inputs)
                remap[idx] = len(new_nodes)
                new_nodes.append(GraphNode(op=nd.op, inputs=in_m, arg_idx=0))
        out_indices.append(remap[a_prog.output_idx])
    new_nodes.append(GraphNode(op=op, inputs=tuple(out_indices), arg_idx=0))
    return prune_dead_nodes(GraphProgram(nodes=tuple(new_nodes), arity=arity))


def make_arg_program(arg_idx: int, arity: int = 3) -> GraphProgram:
    return GraphProgram(nodes=(GraphNode(op="ARG", inputs=(), arg_idx=arg_idx),), arity=arity)
