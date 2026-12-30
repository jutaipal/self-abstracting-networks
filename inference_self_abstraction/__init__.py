"""Inference-Time Self-Abstraction (ITSA) — runtime engine snapshot.

Upstream specialist branch: `inference-time-self-abstraction` (synced from commit `e1d3d0d`,
101 Lean 4.37.1 theorems). Benchmarks, Lean 4 proofs, and ongoing ITSA algorithm development
remain owned by the `inference-time-self-abstraction` branch; this package supplies the minimal
runtime engines (`itsa_engine`, `dynamic_reversible_itsa`, `hierarchical_tri_permission_itsa`)
for SAN-level interoperability via `san.itsa`.
"""
UPSTREAM_BRANCH = "inference-time-self-abstraction"
UPSTREAM_COMMIT = "e1d3d0d"
