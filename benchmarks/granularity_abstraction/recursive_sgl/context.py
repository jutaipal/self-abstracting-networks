"""Use the pinned SAN IR in the parent checkout. The director comes from RC1."""
import os
from pathlib import Path
import sys
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from granularity_abstraction.ir import Expr, GranularLibrary, GranularMacro, GraphBatch, GraphInstance, evaluate_expr


def director_types():
    rc = Path(os.environ["SAN_RC"]).resolve()
    for f, digest in {
        "san/hasa/director.py": "e4c7b7700dad6c716609cf3500421fe11269834d8e12e7269713ff7c8cacd3a0",
        "san/guards/kraft.py": "eb93a324645930887165b565b563da4fc9256c9423793410adcdf6ae0973a23f"
    }.items():
        if sha256((rc/f).read_bytes()).hexdigest() != digest:
            raise ValueError("Use the pinned RC files in README")
    sys.path.insert(0, str(rc))
    # Use a separate, minimal Python package root holding just the two modules.
    from san.hasa import director as d
    if Path(d.__file__).resolve() != rc / "san/hasa/director.py":
        raise RuntimeError("unexpected director import")
    # Repurpose the diagnostic names in this process, preserving the excluded column.
    d.DIRECTOR_FEATURE_NAMES = ("activity", "seed_only_fraction", "weight_alignment", "hint_signal")
    return d
