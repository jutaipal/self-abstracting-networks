"""Optional structural prior schema entry point for `san.core`.

`san.core` deliberately exposes ONLY the optional `StructurePrior` data schema and preset
names. ASA/ASE-specific search schedules, warp tables, and FQW/ASE resolvers live in
`san.asa.schedules` so `san.core` remains tiny and paradigm-neutral.
"""
from __future__ import annotations

from san.asa.schedules import PRIOR_PRESETS, StructurePrior

__all__ = ["PRIOR_PRESETS", "StructurePrior"]
