"""Self-Abstracting Frame Conflict Consolidator (`san.hasa.frame_consolidator`).

Pure Python + stdlib/NumPy implementation (zero PyTorch / SciPy / scikit-learn).

Operationalizes BOTH:
  - Astra's `LocalAssumptions.lean` + `FrameCover.lean` (`cccd47cc`, `7bcdd6bb`, `535ff78c`):
      1. Common executable checker gating all candidate proof routes,
      2. Pairwise assumption-conflict graph + exact 1-frame (0 edges) vs. 2-frame
         (BFS bipartite 2-coloring + explicit frame construction `build`) vs. 3+ frame
         (explicit odd-cycle / triangle certificate!),
      3. Self-abstracting **proof rewriting (`alternatives_iff`)**: retain alternative checked
         proof routes per mechanism and search for a budget-admissible route assignment that
         eliminates odd cycles and collapses `3 frames → 2 frames → 1 frame`!
  - Our `ScaleDrivenThreeAxiomsTheory.lean` & `FrameRewritingHypergraphTheory.lean`:
      When budget tightening (e.g., `2^L > budget_bits` at genome scale) eliminates the
      2-frame-compatible alternative route, emits a **certified unbreakable odd-cycle witness**
      proving that a 3rd permanent axiomatic frame (`Π`) is strictly required!
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ProofRoute:
    """One checked proof / representation route for a mechanism.

    `assumptions` maps independent binary assumption names to:
      - `True`  (`1` — requires assumption to hold),
      - `False` (`0` — requires assumption's negation),
      - `None`  (`*` — assumption left free; omitted keys are also treated as free).
    """

    route_id: str
    tier: str
    assumptions: Dict[str, Optional[bool]]
    mdl_bits: float
    max_err: float
    checker_passed: bool = True
    expression: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route_id": self.route_id,
            "tier": self.tier,
            "assumptions": dict(self.assumptions),
            "mdl_bits": round(float(self.mdl_bits), 2),
            "max_err": round(float(self.max_err), 8),
            "checker_passed": bool(self.checker_passed),
            "expression": self.expression,
        }


@dataclass
class MechanismPortfolio:
    """A mechanism to retain, together with its portfolio of alternative proof routes."""

    mechanism_id: str
    routes: List[ProofRoute] = field(default_factory=list)
    default_route_id: Optional[str] = None


@dataclass
class FrameConsolidationReport:
    """Result of Self-Abstracting Frame Conflict Consolidation."""

    n_frames_required: int
    status: str  # one_frame | two_frames_bipartite | two_frames_after_rewrite | three_plus_frames_odd_cycle | infeasible_empty_route | infeasible_total_budget
    chosen_routes: Dict[str, ProofRoute]
    rewritten_mechanisms: List[str]
    frames: List[Dict[str, bool]]
    frame_assignment: Dict[str, int]
    conflict_edges: List[Tuple[str, str, str]]
    odd_cycle_certificate: Optional[List[str]]
    total_mdl_bits: float
    baseline_n_frames: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_frames_required": self.n_frames_required,
            "baseline_n_frames": self.baseline_n_frames,
            "status": self.status,
            "chosen_routes": {k: v.to_dict() for k, v in self.chosen_routes.items()},
            "rewritten_mechanisms": list(self.rewritten_mechanisms),
            "frames": [dict(f) for f in self.frames],
            "frame_assignment": dict(self.frame_assignment),
            "conflict_edges": [list(e) for e in self.conflict_edges],
            "odd_cycle_certificate": list(self.odd_cycle_certificate) if self.odd_cycle_certificate else None,
            "total_mdl_bits": round(float(self.total_mdl_bits), 2),
        }


def routes_conflict_key(r1: ProofRoute, r2: ProofRoute) -> Optional[str]:
    """Returns the first assumption key on which `r1` and `r2` strictly contradict (`True` vs `False`),
    or `None` if they are mutually compatible."""
    keys = sorted(set(r1.assumptions.keys()) & set(r2.assumptions.keys()))
    for k in keys:
        v1 = r1.assumptions.get(k)
        v2 = r2.assumptions.get(k)
        if v1 is not None and v2 is not None and v1 != v2:
            return k
    return None


def build_conflict_graph(
    chosen: Dict[str, ProofRoute],
) -> Tuple[List[str], Dict[str, List[str]], List[Tuple[str, str, str]]]:
    """Builds Astra's pairwise binary-assumption conflict graph across mechanisms."""
    mids = sorted(chosen.keys())
    adj: Dict[str, List[str]] = {m: [] for m in mids}
    edges: List[Tuple[str, str, str]] = []
    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            m1, m2 = mids[i], mids[j]
            ckey = routes_conflict_key(chosen[m1], chosen[m2])
            if ckey is not None:
                adj[m1].append(m2)
                adj[m2].append(m1)
                edges.append((m1, m2, ckey))
    return mids, adj, edges


def _extract_odd_cycle(parent: Dict[str, Optional[str]], u: str, v: str) -> List[str]:
    """Reconstructs an explicit odd cycle from a same-color BFS cross-edge `(u, v)`."""
    path_u: List[str] = []
    cur: Optional[str] = u
    while cur is not None:
        path_u.append(cur)
        cur = parent.get(cur)
    anc_u = {node: idx for idx, node in enumerate(path_u)}

    path_v: List[str] = []
    cur = v
    while cur is not None and cur not in anc_u:
        path_v.append(cur)
        cur = parent.get(cur)
    lca = cur
    if lca is None:
        return [u, v]
    idx_lca = anc_u[lca]
    cycle = path_u[: idx_lca + 1] + list(reversed(path_v))
    return cycle


def _build_frame_from_class(
    all_keys: Sequence[str],
    chosen: Dict[str, ProofRoute],
    members: Sequence[str],
) -> Dict[str, bool]:
    """Astra's exact `FrameCover.build` constructive realization:
    set bit `k` to `True` iff at least one member in the color class requires `some true`."""
    frame: Dict[str, bool] = {}
    for k in all_keys:
        req_true = any(chosen[m].assumptions.get(k) is True for m in members)
        frame[k] = bool(req_true)
    return frame


def frame_supports_route(frame: Dict[str, bool], route: ProofRoute) -> bool:
    """Executable verifier checking `FrameCover.supports`."""
    for k, val in route.assumptions.items():
        if val is not None and frame.get(k, False) != val:
            return False
    return True


def analyze_fixed_routes(
    chosen: Dict[str, ProofRoute],
) -> Tuple[int, List[Dict[str, bool]], Dict[str, int], List[Tuple[str, str, str]], Optional[List[str]]]:
    """Exact graph-theoretic analysis of a fixed route selection:
      - 0 conflict edges -> 1 frame (explicitly constructed & verified),
      - Bipartite with edges -> 2 frames (BFS 2-coloring + explicit `build` & verification),
      - Odd cycle -> `>= 3` frames (greedy coloring + explicit odd-cycle certificate!).
    """
    mids, adj, edges = build_conflict_graph(chosen)
    all_keys = sorted({k for r in chosen.values() for k in r.assumptions.keys()})

    if not edges:
        f0 = _build_frame_from_class(all_keys, chosen, mids)
        for m in mids:
            assert frame_supports_route(f0, chosen[m])
        return 1, [f0], {m: 0 for m in mids}, edges, None

    # Exact BFS bipartite 2-coloring
    color: Dict[str, int] = {}
    parent: Dict[str, Optional[str]] = {}
    odd_cycle: Optional[List[str]] = None

    for start in mids:
        if start in color:
            continue
        color[start] = 0
        parent[start] = None
        q: deque[str] = deque([start])
        while q and odd_cycle is None:
            u = q.popleft()
            for v in adj[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    parent[v] = u
                    q.append(v)
                elif color[v] == color[u]:
                    odd_cycle = _extract_odd_cycle(parent, u, v)
                    break
        if odd_cycle is not None:
            break

    if odd_cycle is None:
        cls0 = [m for m in mids if color[m] == 0]
        cls1 = [m for m in mids if color[m] == 1]
        f0 = _build_frame_from_class(all_keys, chosen, cls0)
        f1 = _build_frame_from_class(all_keys, chosen, cls1)
        for m in cls0:
            assert frame_supports_route(f0, chosen[m])
        for m in cls1:
            assert frame_supports_route(f1, chosen[m])
        return 2, [f0, f1], color, edges, None

    # Odd cycle detected -> 2 frames are PROVABLY impossible (`triangle_blocks_two`)!
    # Build a valid greedy k-coloring (`k >= 3`) + explicit frames!
    greedy_color: Dict[str, int] = {}
    for m in sorted(mids, key=lambda x: (-len(adj[x]), x)):
        used = {greedy_color[nb] for nb in adj[m] if nb in greedy_color}
        c = 0
        while c in used:
            c += 1
        greedy_color[m] = c
    n_colors = max(greedy_color.values(), default=0) + 1
    frames: List[Dict[str, bool]] = []
    for c in range(n_colors):
        members = [m for m in mids if greedy_color[m] == c]
        fc = _build_frame_from_class(all_keys, chosen, members)
        for m in members:
            assert frame_supports_route(fc, chosen[m])
        frames.append(fc)
    return n_colors, frames, greedy_color, edges, odd_cycle


def extract_checked_witness_pair(
    checker: Callable[[Any], bool],
    u: Any,
    v: Any,
) -> Optional[Tuple[Any, int]]:
    """Runtime analogue of Astra's `LocalAssumptions.selectPair`:
    Checks `u` first (1 check if valid); falls back to `v` if `u` fails."""
    if checker(u):
        return u, 1
    if checker(v):
        return v, 2
    return None


class SelfAbstractingFrameConsolidator:
    """Sleep-phase consolidator implementing Astra's `alternatives_iff` proof rewriting
    under explicit representational error (`er_max`) and MDL cost budget (`budget_bits`).

    Searches alternative checked proof routes per mechanism to minimize:
      1. Primary objective: **number of required axiomatic frames** (`1 < 2 < 3+`),
      2. Secondary objective: **total MDL bit cost** among minimum-frame covers!
    """

    def __init__(self, max_search_states: int = 4096) -> None:
        self.max_search_states = int(max(16, max_search_states))

    def consolidate(
        self,
        portfolios: Sequence[MechanismPortfolio],
        *,
        er_max: float = 0.05,
        route_budget_bits: float = float("inf"),
        total_budget_bits: float = float("inf"),
    ) -> FrameConsolidationReport:
        # 1. Common executable checker gate across every mechanism's alternative routes
        admissible: Dict[str, List[ProofRoute]] = {}
        defaults: Dict[str, ProofRoute] = {}

        for mp in portfolios:
            valid = [
                r
                for r in mp.routes
                if r.checker_passed and r.max_err <= er_max + 1e-12 and r.mdl_bits <= route_budget_bits + 1e-12
            ]
            # Sort each mechanism's admissible routes cheapest MDL first
            valid.sort(key=lambda r: (r.mdl_bits, r.max_err, r.route_id))
            if not valid:
                return FrameConsolidationReport(
                    n_frames_required=0,
                    status="infeasible_empty_route",
                    chosen_routes={},
                    rewritten_mechanisms=[],
                    frames=[],
                    frame_assignment={},
                    conflict_edges=[],
                    odd_cycle_certificate=None,
                    total_mdl_bits=0.0,
                    baseline_n_frames=0,
                )
            admissible[mp.mechanism_id] = valid
            if mp.default_route_id is not None:
                match = [r for r in valid if r.route_id == mp.default_route_id]
                defaults[mp.mechanism_id] = match[0] if match else valid[0]
            else:
                defaults[mp.mechanism_id] = valid[0]

        # 2. Evaluate baseline (cheapest/default proof per mechanism BEFORE rewriting)
        base_k, base_frames, base_assign, base_edges, base_cycle = analyze_fixed_routes(defaults)
        base_mdl = sum(r.mdl_bits for r in defaults.values())

        # The total price is additive and every route combination can be colored.
        # The independent minima thus certify feasibility, even with a DFS cap.
        cheapest = {mid: routes[0] for mid, routes in admissible.items()}
        min_mdl = sum(r.mdl_bits for r in cheapest.values())
        if min_mdl > total_budget_bits + 1e-12:
            return FrameConsolidationReport(
                n_frames_required=0,
                status="infeasible_total_budget",
                chosen_routes={}, rewritten_mechanisms=[], frames=[],
                frame_assignment={}, conflict_edges=[], odd_cycle_certificate=None,
                total_mdl_bits=0.0, baseline_n_frames=base_k,
            )

        if base_mdl > total_budget_bits + 1e-12:
            best_chosen = cheapest
            best_mdl = min_mdl
            best_k, best_frames, best_assign, best_edges, best_cycle = analyze_fixed_routes(cheapest)
        else:
            best_chosen = dict(defaults)
            best_mdl = base_mdl
            best_k, best_frames, best_assign = base_k, base_frames, base_assign
            best_edges, best_cycle = base_edges, base_cycle

        # 3. Proof-rewriting search (`alternatives_iff`): try alternative checked routes
        #    to eliminate conflicts (`3+ → 2 → 1` frames) within `total_budget_bits`!
        mids = sorted(admissible.keys())
        states_visited = 0
        current: Dict[str, ProofRoute] = {}

        def _dfs(idx: int, cur_mdl: float) -> None:
            nonlocal states_visited, best_k, best_mdl, best_chosen, best_frames, best_assign, best_edges, best_cycle
            if states_visited >= self.max_search_states:
                return
            if cur_mdl > total_budget_bits + 1e-12:
                return
            if idx == len(mids):
                states_visited += 1
                k, frames, assign, edges, cycle = analyze_fixed_routes(current)
                if (k < best_k) or (k == best_k and cur_mdl < best_mdl - 1e-9):
                    best_k = k
                    best_mdl = cur_mdl
                    best_chosen = dict(current)
                    best_frames = frames
                    best_assign = assign
                    best_edges = edges
                    best_cycle = cycle
                return

            m = mids[idx]
            for route in admissible[m]:
                if states_visited >= self.max_search_states:
                    break
                # Prune if we already achieved optimal 1-frame and cur_mdl already exceeds best_mdl
                next_mdl = cur_mdl + route.mdl_bits
                if next_mdl > total_budget_bits + 1e-12:
                    continue
                if best_k == 1 and next_mdl >= best_mdl - 1e-9:
                    continue
                current[m] = route
                _dfs(idx + 1, next_mdl)
            current.pop(m, None)

        # A caller's one-frame default can still lose on the secondary objective.
        if best_k > 1 or best_mdl > min_mdl + 1e-9:
            _dfs(0, 0.0)

        rewritten = sorted(
            m for m in mids if best_chosen[m].route_id != defaults[m].route_id
        )
        if best_k == 1:
            status = "one_frame"
        elif best_k == 2:
            status = "two_frames_after_rewrite" if (rewritten and base_k > 2) else "two_frames_bipartite"
        else:
            status = "three_plus_frames_odd_cycle"

        return FrameConsolidationReport(
            n_frames_required=best_k,
            status=status,
            chosen_routes=best_chosen,
            rewritten_mechanisms=rewritten,
            frames=best_frames,
            frame_assignment=best_assign,
            conflict_edges=best_edges,
            odd_cycle_certificate=best_cycle,
            total_mdl_bits=round(best_mdl, 2),
            baseline_n_frames=base_k,
        )


__all__ = [
    "FrameConsolidationReport",
    "MechanismPortfolio",
    "ProofRoute",
    "SelfAbstractingFrameConsolidator",
    "analyze_fixed_routes",
    "build_conflict_graph",
    "extract_checked_witness_pair",
    "frame_supports_route",
    "routes_conflict_key",
]
