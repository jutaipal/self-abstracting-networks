"""Backward-compatibility shim re-exporting canonical Lean-4-verified theory primitives
from `san.guards` (`CoveringNetKraftGate`, `SpectralRLCTPhaseSwitch`, `UniversalVilleSwitch`,
`conformal_hypersphere_denoise`).
"""
from __future__ import annotations

from san.guards import (
    CoveringNetKraftGate,
    SpectralRLCTPhaseSwitch,
    UniversalVilleSwitch,
    conformal_hypersphere_denoise,
)

__all__ = [
    "CoveringNetKraftGate",
    "SpectralRLCTPhaseSwitch",
    "UniversalVilleSwitch",
    "conformal_hypersphere_denoise",
]
