"""Unified Self-Abstracting Multi-Modality Graph/Sequence Language (`san.lang`).

Zero torch dependency at import (pure NumPy/SciPy). Synthesizes the invariants of:
  - `san.fhs` (Functional Hypersphere Subtraction + composable random-noise primitives)
  - `self-abstracting-lang-v4` (weighted/global IR, anytime Kraft-MDL guard, molecules)
  - `rsgl-v05` (Nonlinear Newton-IFT adjoints, Variance-Component EB pooling, logic DAGs)
"""
from san.lang.ir import (
    FixpointSolution,
    TypedGraphTask,
    UnifiedGraphDiscoveryResult,
    discover_unified_graph_program,
    estimate_spectral_norm_power_iter,
    eval_vector_leashed_percolation,
    nonlinear_ift_param_gradient_1reg,
    solve_nonlinear_fixpoint_1reg,
    solve_nonlinear_fixpoint_2reg,
)

from san.lang.dag_logic import (
    GATE_TYPES,
    LogicCircuitDAG,
    build_circuit_dag,
    dag_gate_belief_propagation,
    dag_topo_backward_observability,
    dag_topo_depth,
    extract_circuit_arm_features,
    make_alu_cla_circuit,
    make_array_multiplier_circuit,
    make_priority_interrupt_circuit,
    parse_iscas85_bench,
    simulate_circuit_ground_truth,
)

__all__ = [
    "FixpointSolution",
    "GATE_TYPES",
    "LogicCircuitDAG",
    "TypedGraphTask",
    "UnifiedGraphDiscoveryResult",
    "build_circuit_dag",
    "dag_gate_belief_propagation",
    "dag_topo_backward_observability",
    "dag_topo_depth",
    "discover_unified_graph_program",
    "estimate_spectral_norm_power_iter",
    "eval_vector_leashed_percolation",
    "extract_circuit_arm_features",
    "make_alu_cla_circuit",
    "make_array_multiplier_circuit",
    "make_priority_interrupt_circuit",
    "nonlinear_ift_param_gradient_1reg",
    "parse_iscas85_bench",
    "simulate_circuit_ground_truth",
    "solve_nonlinear_fixpoint_1reg",
    "solve_nonlinear_fixpoint_2reg",
]
