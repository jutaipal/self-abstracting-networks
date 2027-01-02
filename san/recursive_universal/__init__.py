"""
SANA — SANA Abstracts Networks Adaptively (Finnish: "word").

Minimal 5-Primitive Universal Recursive Solver (`SANA` / `RecursiveSCurHASA`)
and homoiconic GraphLan VM (`SANAVM` / `GraphLanVM`).

Unifies H-ASA (closure peeling + Kraft/Ville MDL), SC (dual-basis kaleidoscope
exploration + label-free structural transfer), and urH-ASA (oblique active
interventional direction) into one self-applying kernel with Recursive Meta-Sleep
(self-abstraction of the solver's own learned rules to prevent ad-hoc bloat).

Zero PyTorch at import; pure NumPy/SciPy.
"""

from .graph_equiv import (
    GraphCorpusCompressionReport,
    budgeted_ir_2fwl_signature,
    build_rook_4x4,
    build_shrikhande,
    compress_graph_corpus,
    f2_bridge_cohomology_signature,
    fwl2_structural_signature,
    hierarchical_graph_signature,
)
from .graphlan import (
    GNode,
    GraphLanVM,
    GraphProgram,
    build_recursive_solver_graphlan,
    project_to_interpretable,
)
from .sklearn_adapter import SANARegressor
from .solver import (
    MetaSleepReport,
    ObliqueInterventionProposal,
    RecursiveSCurHASA,
    SeamSpec,
    SolveReport,
)

# Official recursive name aliases: SANA = SANA Abstracts Networks Adaptively
SANA = RecursiveSCurHASA
SANAVM = GraphLanVM
build_sana_graphlan = build_recursive_solver_graphlan

__all__ = [
    "GNode",
    "GraphCorpusCompressionReport",
    "GraphLanVM",
    "GraphProgram",
    "MetaSleepReport",
    "ObliqueInterventionProposal",
    "RecursiveSCurHASA",
    "SANA",
    "SANARegressor",
    "SANAVM",
    "SeamSpec",
    "SolveReport",
    "budgeted_ir_2fwl_signature",
    "build_recursive_solver_graphlan",
    "build_rook_4x4",
    "build_sana_graphlan",
    "build_shrikhande",
    "compress_graph_corpus",
    "f2_bridge_cohomology_signature",
    "fwl2_structural_signature",
    "hierarchical_graph_signature",
    "project_to_interpretable",
]
