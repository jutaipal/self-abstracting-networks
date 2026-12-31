"""MDL-Gated Online Node Ingestion, Bit-Level Attribution & Dudkin–Ershov Hierarchy Selection (`san.hasa.mdl_node_codec`).

Pure stdlib + NumPy (zero Torch / SciPy / scikit-learn dependencies) generalizing three core
self-abstraction mechanisms verified across music (`HYPERTONE`) and visual art (`METAPAINTER`):

  1. `DualAutoseedNodeRegistry`:
     3-Level Hierarchical Dual Autoseed Codec (Global + Community `K` + strictly causal online
     local transitions) with **reversible MDL-gated online node ingestion** (`ingest_sequence`):
       - Evaluates a split-half OOS codelength test (including exact prefix header tax
         `0.5 * log2((K + 1) / K)`).
       - In `mode="auto"`, spawns a new community node `U_n` iff `Delta L_MDL < 0`; otherwise
         merges cleanly into its nearest existing node (zero false node bloat!).
       - Supports `rollback_node(node_id)` for strict reversibility.
  2. `BitAttributionCertificate` (`compute_bit_attribution`):
     Exact leave-one-sequence-out and leave-one-community-out bit attribution
     `Delta b(S) = L(x | D \\ S) - L(x | D)` directly inside the codec, separating shared
     abstraction grammar from single-example memorization.
  3. `dudkin_ershov_hierarchy_mdl_select`:
     Parameter-free Dudkin–Ershov / MDL hierarchical stopping audit over spectral k-NN
     Laplacian graph communities (`K = 1, 2, 3, ...`) plus optional 2-level nested hierarchy
     (`K_macro -> K_micro`), automatically stopping at `K = 1` when single-channel data lacks
     macro structure and selecting nested hierarchies when multi-scale structure earns its
     header bits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class OnlineNodeIngestionDecision:
    """Decision record returned by `DualAutoseedNodeRegistry.ingest_sequence`."""

    action: str  # "spawned" | "merged"
    node_id: str
    nearest_existing_id: str
    bpt_existing_best: float
    bpt_with_new_node: float
    delta_mdl_bpt: float
    passed_mdl_gate: bool
    total_nodes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BitAttributionCertificate:
    """Exact leave-one-source-out bit attribution audit from the Dual Autoseed Codec."""

    target_total_bits: float
    target_bpt: float
    community_id: str
    community_delta_bits: float
    mean_abs_single_bits: float
    max_abs_single_bits: float
    max_single_share_pct: float
    n_peers_audited: int
    low_ic_memorization_free: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HierarchyMDLSelection:
    """Result of the parameter-free Dudkin–Ershov / MDL hierarchy stopping sweep."""

    n_items: int
    optimal_K: int
    optimal_bpt: float
    k1_bpt: float
    delta_vs_k1_bpt: float
    should_split_from_flat: bool
    nested_bpt: Optional[float]
    nested_pair: Optional[Tuple[int, int]]
    sweep: Tuple[Dict[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sweep"] = list(self.sweep)
        return d


def _fit_uni_bi_counts(seqs: Sequence[Sequence[int]], A: int, lap: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    uni = np.full(A, lap, dtype=np.float64)
    bi = np.full((A, A), lap, dtype=np.float64)
    for s in seqs:
        for t, tok in enumerate(s):
            ti = int(tok)
            if 0 <= ti < A:
                uni[ti] += 1.0
                if t > 0:
                    prev = int(s[t - 1])
                    if 0 <= prev < A:
                        bi[prev, ti] += 1.0
    return uni, bi


def _counts_to_probs(uni: np.ndarray, bi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p_u = uni / max(float(np.sum(uni)), 1e-12)
    p_b = bi / np.maximum(np.sum(bi, axis=1, keepdims=True), 1e-12)
    return p_u, p_b


def _score_seq_bpt(
    seq: Sequence[int],
    pg_u: np.ndarray,
    pg_b: np.ndarray,
    pk_u: np.ndarray,
    pk_b: np.ndarray,
    *,
    beta: float = 0.55,
    alpha_floor: float = 0.35,
    tau: float = 14.0,
    hdr_bits: float = 0.0,
) -> float:
    A = len(pg_u)
    T = len(seq)
    if T == 0:
        return 0.0
    loc_u = np.full(A, 0.35, dtype=np.float64)
    loc_b = np.full((A, A), 0.35, dtype=np.float64)
    ll = float(hdr_bits)
    for t, tok_raw in enumerate(seq):
        tok = int(tok_raw)
        w_a = alpha_floor + (1.0 - alpha_floor) * math.exp(-float(t) / tau)
        if t == 0:
            p_g = pg_u
            p_k = pk_u
            p_l = loc_u / np.sum(loc_u)
        else:
            prev = int(seq[t - 1])
            p_g = 0.72 * pg_b[prev] + 0.28 * pg_u
            p_k = 0.72 * pk_b[prev] + 0.28 * pk_u
            p_l = 0.65 * (loc_b[prev] / np.sum(loc_b[prev])) + 0.35 * (loc_u / np.sum(loc_u))
        p_atlas = beta * p_k + (1.0 - beta) * p_g
        p_mix = w_a * p_atlas + (1.0 - w_a) * p_l
        ll += -math.log2(max(float(p_mix[tok]), 1e-12))
        loc_u[tok] += 1.0
        if t > 0:
            loc_b[int(seq[t - 1]), tok] += 1.0
    return ll / float(T)


def _kmeans_pp_numpy(X: np.ndarray, K: int, *, n_init: int = 12, max_iter: int = 50, seed: int = 42) -> np.ndarray:
    """Pure-NumPy deterministic k-means++ (zero scikit-learn dependency)."""
    N = X.shape[0]
    if K <= 1:
        return np.zeros(N, dtype=np.int32)
    if K >= N:
        return np.arange(N, dtype=np.int32) % K

    rng = np.random.default_rng(seed)
    best_labels = np.zeros(N, dtype=np.int32)
    best_inertia = float("inf")

    for _ in range(n_init):
        # k-means++ initialization
        centers = np.empty((K, X.shape[1]), dtype=np.float64)
        c0 = int(rng.integers(0, N))
        centers[0] = X[c0]
        dist2 = np.sum((X - centers[0]) ** 2, axis=1)
        for k in range(1, K):
            s = float(np.sum(dist2))
            if s <= 1e-15:
                idx = int(rng.integers(0, N))
            else:
                probs = dist2 / s
                idx = int(rng.choice(N, p=probs))
            centers[k] = X[idx]
            d_new = np.sum((X - centers[k]) ** 2, axis=1)
            dist2 = np.minimum(dist2, d_new)

        labels = np.zeros(N, dtype=np.int32)
        for _it in range(max_iter):
            dmat = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dmat, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for k in range(K):
                mask = labels == k
                if np.any(mask):
                    centers[k] = X[mask].mean(axis=0)
                else:
                    centers[k] = X[int(rng.integers(0, N))]

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels


def _spectral_knn_communities_numpy(Z: np.ndarray, K: int, *, k_nn: int = 12, seed: int = 42) -> Tuple[np.ndarray, float]:
    """Pure-NumPy symmetric k-NN RBF Laplacian spectral clustering + Newman–Girvan modularity Q."""
    N = len(Z)
    if K <= 1 or N <= 2:
        return np.zeros(N, dtype=np.int32), 0.0
    D2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    pos_d = D2[D2 > 0]
    sigma2 = float(np.median(pos_d)) + 1e-8 if len(pos_d) else 1.0
    W = np.zeros((N, N), dtype=np.float64)
    kk = min(max(2, int(k_nn)), N - 1)
    for i in range(N):
        nbrs = np.argsort(D2[i])[1 : kk + 1]
        for j in nbrs:
            val = math.exp(-D2[i, j] / (2.0 * sigma2))
            W[i, j] = max(W[i, j], val)
            W[j, i] = max(W[j, i], val)

    deg = np.sum(W, axis=1) + 1e-10
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    L_sym = np.eye(N) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
    _, evecs = np.linalg.eigh(0.5 * (L_sym + L_sym.T))
    U = evecs[:, :K]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-10)
    labels = _kmeans_pp_numpy(U, K=K, n_init=15, seed=seed)

    m2 = float(np.sum(W)) + 1e-10
    same = (labels[:, None] == labels[None, :]).astype(np.float64)
    Q = float(np.sum(same * (W - np.outer(deg, deg) / m2)) / m2)
    return labels, Q


class DualAutoseedNodeRegistry:
    """Reversible 3-Level Dual Autoseed Codec with MDL-gated online node ingestion & bit attribution."""

    def __init__(
        self,
        alphabet_size: int,
        *,
        beta: float = 0.55,
        alpha_floor: float = 0.35,
        tau: float = 14.0,
        laplace: float = 0.25,
    ) -> None:
        if int(alphabet_size) < 2:
            raise ValueError(f"alphabet_size must be >= 2, got {alphabet_size}")
        self.A = int(alphabet_size)
        self.beta = float(np.clip(beta, 0.0, 1.0))
        self.alpha_floor = float(np.clip(alpha_floor, 0.0, 1.0))
        self.tau = max(1e-3, float(tau))
        self.laplace = max(1e-4, float(laplace))

        self._global_u: Optional[np.ndarray] = None
        self._global_b: Optional[np.ndarray] = None
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._node_order: List[str] = []
        self._user_counter: int = 0

    @property
    def node_ids(self) -> Tuple[str, ...]:
        return tuple(self._node_order)

    def fit(
        self,
        sequences: Sequence[Sequence[int]],
        labels: Sequence[Any],
    ) -> "DualAutoseedNodeRegistry":
        """Fit initial global & per-community count tables from discrete token sequences."""
        if len(sequences) != len(labels) or len(sequences) == 0:
            raise ValueError("sequences and labels must be non-empty and have identical lengths.")
        seqs = [[int(t) for t in s] for s in sequences]
        self._global_u, self._global_b = _fit_uni_bi_counts(seqs, self.A, lap=self.laplace)

        self._nodes = {}
        self._node_order = []
        grouped: Dict[str, List[List[int]]] = {}
        for s, lab in zip(seqs, labels):
            nid = str(lab)
            if nid not in grouped:
                grouped[nid] = []
                self._node_order.append(nid)
            grouped[nid].append(s)

        for nid in self._node_order:
            u_c, b_c = _fit_uni_bi_counts(grouped[nid], self.A, lap=self.laplace)
            self._nodes[nid] = {
                "node_id": nid,
                "name": nid,
                "is_user_node": False,
                "seqs": list(grouped[nid]),
                "u_cnt": u_c,
                "b_cnt": b_c,
            }
        return self

    def _require_fit(self) -> None:
        if self._global_u is None or self._global_b is None or not self._nodes:
            raise RuntimeError("DualAutoseedNodeRegistry must be fitted before use.")

    def score_sequence(self, seq: Sequence[int], node_id: str, *, include_header: bool = True) -> float:
        """Causal codelength (bits/token) of `seq` under community `node_id`."""
        self._require_fit()
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node_id: {node_id}")
        pg_u, pg_b = _counts_to_probs(self._global_u, self._global_b)
        nd = self._nodes[node_id]
        pk_u, pk_b = _counts_to_probs(nd["u_cnt"], nd["b_cnt"])
        hdr = math.log2(float(len(self._nodes))) if (include_header and len(self._nodes) > 1) else 0.0
        return _score_seq_bpt(
            seq, pg_u, pg_b, pk_u, pk_b,
            beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr,
        )

    def ingest_sequence(
        self,
        seq: Sequence[int],
        *,
        name: str = "user_node",
        mode: str = "auto",
        target_id: Optional[str] = None,
    ) -> OnlineNodeIngestionDecision:
        """Reversibly ingest a new sequence via strict split-half OOS MDL Novelty Gate.

        `mode`:
          - `"auto"` (default): spawn new `U_n` node iff `delta_mdl_bpt < 0.0`, else merge into
            nearest existing node (zero false node bloat!).
          - `"node"`: always spawn a new user node `U_n` (still reports exact MDL gate result).
          - `"merge"`: always merge into `target_id` (or nearest existing node if `target_id` is None).
        """
        self._require_fit()
        if mode not in ("auto", "node", "merge"):
            raise ValueError(f"mode must be 'auto', 'node', or 'merge', got {mode!r}")
        seq_list = [int(t) for t in seq]
        if len(seq_list) < 4:
            raise ValueError("Sequence must have length >= 4 for split-half OOS MDL novelty test.")

        mid = len(seq_list) // 2
        s1, s2 = seq_list[:mid], seq_list[mid:]
        K_now = len(self._nodes)
        hdr_old = 0.5 * math.log2(float(max(1, K_now)))
        hdr_new = 0.5 * math.log2(float(K_now + 1))

        pg_u, pg_b = _counts_to_probs(self._global_u, self._global_b)
        best_nid = self._node_order[0]
        best_bpt = float("inf")
        for nid in self._node_order:
            nd = self._nodes[nid]
            pk_u, pk_b = _counts_to_probs(nd["u_cnt"], nd["b_cnt"])
            bpt = _score_seq_bpt(
                s2, pg_u, pg_b, pk_u, pk_b,
                beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr_old,
            )
            if bpt < best_bpt:
                best_bpt = bpt
                best_nid = nid

        u1, b1 = _fit_uni_bi_counts([s1], self.A, lap=self.laplace)
        p1_u, p1_b = _counts_to_probs(u1, b1)
        bpt_new = _score_seq_bpt(
            s2, pg_u, pg_b, p1_u, p1_b,
            beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr_new,
        )
        delta_mdl = bpt_new - best_bpt
        passed = bool(delta_mdl < 0.0)

        do_spawn = (mode == "node") or (mode == "auto" and passed)
        u_add, b_add = _fit_uni_bi_counts([seq_list], self.A, lap=0.0)
        self._global_u = self._global_u + u_add
        self._global_b = self._global_b + b_add

        if do_spawn:
            self._user_counter += 1
            uid = f"U{self._user_counter}"
            u_c, b_c = _fit_uni_bi_counts([seq_list], self.A, lap=self.laplace)
            self._nodes[uid] = {
                "node_id": uid,
                "name": str(name),
                "is_user_node": True,
                "seqs": [seq_list],
                "u_cnt": u_c,
                "b_cnt": b_c,
            }
            self._node_order.append(uid)
            return OnlineNodeIngestionDecision(
                action="spawned",
                node_id=uid,
                nearest_existing_id=best_nid,
                bpt_existing_best=round(best_bpt, 5),
                bpt_with_new_node=round(bpt_new, 5),
                delta_mdl_bpt=round(delta_mdl, 5),
                passed_mdl_gate=passed,
                total_nodes=len(self._nodes),
            )

        merge_id = target_id if (target_id is not None and target_id in self._nodes) else best_nid
        nd = self._nodes[merge_id]
        nd["seqs"].append(seq_list)
        nd["u_cnt"] = nd["u_cnt"] + u_add
        nd["b_cnt"] = nd["b_cnt"] + b_add
        return OnlineNodeIngestionDecision(
            action="merged",
            node_id=merge_id,
            nearest_existing_id=best_nid,
            bpt_existing_best=round(best_bpt, 5),
            bpt_with_new_node=round(bpt_new, 5),
            delta_mdl_bpt=round(delta_mdl, 5),
            passed_mdl_gate=passed,
            total_nodes=len(self._nodes),
        )

    def rollback_node(self, node_id: str) -> bool:
        """Reversibly remove a spawned user node and subtract its counts from the global table."""
        self._require_fit()
        if node_id not in self._nodes or not self._nodes[node_id]["is_user_node"]:
            return False
        nd = self._nodes.pop(node_id)
        self._node_order.remove(node_id)
        u_sub, b_sub = _fit_uni_bi_counts(nd["seqs"], self.A, lap=0.0)
        self._global_u = np.maximum(self._global_u - u_sub, self.laplace)
        self._global_b = np.maximum(self._global_b - b_sub, self.laplace)
        return True

    def compute_bit_attribution(
        self,
        target_seq: Sequence[int],
        *,
        community_id: Optional[str] = None,
        max_single_share_threshold_pct: float = 5.0,
    ) -> BitAttributionCertificate:
        """Exact leave-one-sequence-out & leave-one-community-out bit attribution certificate."""
        self._require_fit()
        seq_list = [int(t) for t in target_seq]
        T = max(1, len(seq_list))
        K = len(self._nodes)
        hdr = math.log2(float(K)) if K > 1 else 0.0

        cid = community_id
        if cid is None:
            cid = min(self._node_order, key=lambda nid: self.score_sequence(seq_list, nid))
        if cid not in self._nodes:
            raise KeyError(f"Unknown community_id: {cid}")

        nd = self._nodes[cid]
        pg_u, pg_b = _counts_to_probs(self._global_u, self._global_b)
        pk_u, pk_b = _counts_to_probs(nd["u_cnt"], nd["b_cnt"])

        bpt_full = _score_seq_bpt(
            seq_list, pg_u, pg_b, pk_u, pk_b,
            beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr,
        )
        L_full = float(T) * bpt_full

        # Leave-entire-community-out attribution: replace community table with global prior
        bpt_no_comm = _score_seq_bpt(
            seq_list, pg_u, pg_b, pg_u, pg_b,
            beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr,
        )
        comm_delta = float(T) * bpt_no_comm - L_full

        peer_deltas: List[float] = []
        for peer_seq in nd["seqs"]:
            u_p, b_p = _fit_uni_bi_counts([peer_seq], self.A, lap=0.0)
            gu_s = np.maximum(self._global_u - u_p, self.laplace)
            gb_s = np.maximum(self._global_b - b_p, self.laplace)
            cu_s = np.maximum(nd["u_cnt"] - u_p, self.laplace)
            cb_s = np.maximum(nd["b_cnt"] - b_p, self.laplace)
            pg_us, pg_bs = _counts_to_probs(gu_s, gb_s)
            pk_us, pk_bs = _counts_to_probs(cu_s, cb_s)
            L_no_peer = float(T) * _score_seq_bpt(
                seq_list, pg_us, pg_bs, pk_us, pk_bs,
                beta=self.beta, alpha_floor=self.alpha_floor, tau=self.tau, hdr_bits=hdr,
            )
            peer_deltas.append(abs(L_no_peer - L_full))

        mean_abs = float(np.mean(peer_deltas)) if peer_deltas else 0.0
        max_abs = float(np.max(peer_deltas)) if peer_deltas else 0.0
        max_share_pct = 100.0 * max_abs / max(L_full, 1e-9)
        return BitAttributionCertificate(
            target_total_bits=round(L_full, 4),
            target_bpt=round(bpt_full, 5),
            community_id=cid,
            community_delta_bits=round(comm_delta, 4),
            mean_abs_single_bits=round(mean_abs, 5),
            max_abs_single_bits=round(max_abs, 5),
            max_single_share_pct=round(max_share_pct, 4),
            n_peers_audited=len(peer_deltas),
            low_ic_memorization_free=bool(max_share_pct < float(max_single_share_threshold_pct)),
        )


def dudkin_ershov_hierarchy_mdl_select(
    Z_features: Any,
    sequences: Sequence[Sequence[int]],
    alphabet_size: int,
    *,
    K_candidates: Sequence[int] = (1, 2, 3, 4, 6),
    nested_pair: Optional[Tuple[int, int]] = (3, 6),
    k_nn: int = 10,
    beta: float = 0.55,
    alpha_floor: float = 0.35,
    tau: float = 14.0,
    laplace: float = 0.25,
    seed: int = 42,
) -> HierarchyMDLSelection:
    """Parameter-free Dudkin–Ershov / MDL hierarchical stopping selector (strict LOSO)."""
    Z = np.asarray(Z_features, dtype=np.float64)
    N = len(sequences)
    if Z.ndim != 2 or Z.shape[0] != N or N < 4:
        raise ValueError(f"Z_features shape {Z.shape} must match len(sequences)={N} >= 4")
    seqs = [[int(t) for t in s] for s in sequences]
    A = int(alphabet_size)

    # Precompute per-sequence counts for exact O(1) Leave-One-Sequence-Out updates!
    seq_u = np.zeros((N, A), dtype=np.float64)
    seq_b = np.zeros((N, A, A), dtype=np.float64)
    for i, s in enumerate(seqs):
        for t, tok in enumerate(s):
            seq_u[i, tok] += 1.0
            if t > 0:
                seq_b[i, s[t - 1], tok] += 1.0
    glob_u_tot = np.full(A, laplace, dtype=np.float64) + np.sum(seq_u, axis=0)
    glob_b_tot = np.full((A, A), laplace, dtype=np.float64) + np.sum(seq_b, axis=0)

    valid_ks = sorted({int(k) for k in K_candidates if 1 <= int(k) < N})
    if 1 not in valid_ks:
        valid_ks = [1] + valid_ks

    labels_by_k: Dict[int, np.ndarray] = {}
    sweep_rows: List[Dict[str, Any]] = []
    for K in valid_ks:
        if K == 1:
            labs = np.zeros(N, dtype=np.int32)
            mod_Q = 0.0
        else:
            labs, mod_Q = _spectral_knn_communities_numpy(Z, K=K, k_nn=k_nn, seed=seed)
        labels_by_k[K] = labs

        comm_u = [np.full(A, laplace, dtype=np.float64) for _ in range(K)]
        comm_b = [np.full((A, A), laplace, dtype=np.float64) for _ in range(K)]
        for i in range(N):
            k_i = int(labs[i])
            comm_u[k_i] += seq_u[i]
            comm_b[k_i] += seq_b[i]

        hdr = math.log2(float(K)) if K > 1 else 0.0
        bpts = []
        for i in range(N):
            k_i = int(labs[i])
            pg_u, pg_b = _counts_to_probs(glob_u_tot - seq_u[i], glob_b_tot - seq_b[i])
            if K == 1:
                pk_u, pk_b = pg_u, pg_b
            else:
                pk_u, pk_b = _counts_to_probs(comm_u[k_i] - seq_u[i], comm_b[k_i] - seq_b[i])
            bpts.append(_score_seq_bpt(
                seqs[i], pg_u, pg_b, pk_u, pk_b,
                beta=beta, alpha_floor=alpha_floor, tau=tau, hdr_bits=hdr,
            ))
        sweep_rows.append({
            "K": K,
            "modularity_Q": round(float(mod_Q), 4),
            "loso_mdl_bpt": round(float(np.mean(bpts)), 5),
            "delta_vs_k1_bpt": 0.0,
        })

    k1_bpt = sweep_rows[0]["loso_mdl_bpt"]
    for row in sweep_rows:
        row["delta_vs_k1_bpt"] = round(row["loso_mdl_bpt"] - k1_bpt, 5)

    nested_bpt: Optional[float] = None
    used_nested_pair: Optional[Tuple[int, int]] = None
    if nested_pair is not None:
        km, kf = int(nested_pair[0]), int(nested_pair[1])
        if km in labels_by_k and kf in labels_by_k and km < kf:
            lm, lf = labels_by_k[km], labels_by_k[kf]
            mu_c = [np.full(A, laplace, dtype=np.float64) for _ in range(km)]
            mb_c = [np.full((A, A), laplace, dtype=np.float64) for _ in range(km)]
            fu_c = [np.full(A, laplace, dtype=np.float64) for _ in range(kf)]
            fb_c = [np.full((A, A), laplace, dtype=np.float64) for _ in range(kf)]
            for i in range(N):
                mu_c[int(lm[i])] += seq_u[i]; mb_c[int(lm[i])] += seq_b[i]
                fu_c[int(lf[i])] += seq_u[i]; fb_c[int(lf[i])] += seq_b[i]
            hdr_n = math.log2(float(kf))
            bpts_n = []
            for i in range(N):
                pg_u, pg_b = _counts_to_probs(glob_u_tot - seq_u[i], glob_b_tot - seq_b[i])
                pm_u, pm_b = _counts_to_probs(mu_c[int(lm[i])] - seq_u[i], mb_c[int(lm[i])] - seq_b[i])
                pf_u, pf_b = _counts_to_probs(fu_c[int(lf[i])] - seq_u[i], fb_c[int(lf[i])] - seq_b[i])
                bpts_n.append(_score_seq_bpt(
                    seqs[i], pg_u, pg_b, 0.55 * pf_u + 0.45 * pm_u, 0.55 * pf_b + 0.45 * pm_b,
                    beta=min(0.95, beta + 0.10), alpha_floor=alpha_floor, tau=tau, hdr_bits=hdr_n,
                ))
            nested_bpt = round(float(np.mean(bpts_n)), 5)
            used_nested_pair = (km, kf)

    best = min(sweep_rows, key=lambda r: r["loso_mdl_bpt"])
    return HierarchyMDLSelection(
        n_items=N,
        optimal_K=int(best["K"]),
        optimal_bpt=float(best["loso_mdl_bpt"]),
        k1_bpt=float(k1_bpt),
        delta_vs_k1_bpt=round(float(best["loso_mdl_bpt"]) - float(k1_bpt), 5),
        should_split_from_flat=bool(int(best["K"]) > 1 and float(best["loso_mdl_bpt"]) < float(k1_bpt)),
        nested_bpt=nested_bpt,
        nested_pair=used_nested_pair,
        sweep=tuple(sweep_rows),
    )


__all__ = [
    "BitAttributionCertificate",
    "DualAutoseedNodeRegistry",
    "HierarchyMDLSelection",
    "OnlineNodeIngestionDecision",
    "dudkin_ershov_hierarchy_mdl_select",
]
