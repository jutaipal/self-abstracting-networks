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

from san.lang.molecular import (
    MolecularGraph,
    extract_molecular_graph_primitives,
    load_esol_molecules_pure_python,
    parse_smiles_to_graph,
    scaffold_disjoint_split,
)

from san.lang.lifelong_director import (
    LifelongStepReport,
    MacroRegistryEntry,
    PolymorphicLifelongLanguageDirector,
    PolymorphicTaskItem,
    anytime_kraft_ville_penalty_bits,
)

from san.lang.egraph import (
    Const,
    EGraph,
    Expr,
    Op,
    Var,
    compile_and_compress_expr,
    eval_expr_numpy,
)
from san.lang.multitask_eb import (
    MultiTaskEBResult,
    run_multitask_eb_pool,
)

__all__ = [
    "Const",
    "EGraph",
    "Expr",
    "FixpointSolution",
    "GATE_TYPES",
    "LifelongStepReport",
    "LogicCircuitDAG",
    "MacroRegistryEntry",
    "MolecularGraph",
    "MultiTaskEBResult",
    "Op",
    "PolymorphicLifelongLanguageDirector",
    "PolymorphicTaskItem",
    "TypedGraphTask",
    "UnifiedGraphDiscoveryResult",
    "Var",
    "anytime_kraft_ville_penalty_bits",
    "build_circuit_dag",
    "compile_and_compress_expr",
    "dag_gate_belief_propagation",
    "dag_topo_backward_observability",
    "dag_topo_depth",
    "discover_unified_graph_program",
    "estimate_spectral_norm_power_iter",
    "eval_expr_numpy",
    "eval_vector_leashed_percolation",
    "extract_circuit_arm_features",
    "extract_molecular_graph_primitives",
    "load_esol_molecules_pure_python",
    "make_alu_cla_circuit",
    "make_array_multiplier_circuit",
    "make_priority_interrupt_circuit",
    "nonlinear_ift_param_gradient_1reg",
    "parse_iscas85_bench",
    "parse_smiles_to_graph",
    "run_multitask_eb_pool",
    "scaffold_disjoint_split",
    "simulate_circuit_ground_truth",
    "solve_nonlinear_fixpoint_1reg",
    "solve_nonlinear_fixpoint_2reg",
]
