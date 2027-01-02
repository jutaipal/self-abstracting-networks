"""
Minimal 5-Primitive Universal Recursive Solver: `RecursiveSCurHASA`.

Unifies H-ASA (closure peeling + Kraft/Ville MDL), SC (dual-basis kaleidoscope
exploration + label-free structural transfer), and urH-ASA (oblique active
interventional direction) into one self-applying kernel with Recursive Meta-Sleep
(self-abstraction of the solver's own learned rules to prevent ad-hoc bloat).

Zero PyTorch at import; pure NumPy/SciPy.
"""

from .solver import (
    MetaSleepReport,
    ObliqueInterventionProposal,
    RecursiveSCurHASA,
    SeamSpec,
    SolveReport,
)

__all__ = [
    "MetaSleepReport",
    "ObliqueInterventionProposal",
    "RecursiveSCurHASA",
    "SeamSpec",
    "SolveReport",
]
