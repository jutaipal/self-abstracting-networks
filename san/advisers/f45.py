"""F45. Audit declared distinctions on inputs, representations and decisions.

A probe is a matched pair. Its contract must be independent of this evaluator.
Exact equality and insensitivity at a chosen readout tolerance are separate.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Contrast:
    name: str
    before: object
    after: object
    change: bool = True  # False for a nuisance that should preserve the decision.


@dataclass(frozen=True)
class Finding:
    name: str
    outcome: str
    same_input: bool
    same_representation: bool
    same_readout: bool
    delta: float


@dataclass(frozen=True)
class F45Report:
    findings: tuple[Finding, ...]
    missing: tuple[str, ...]

    @property
    def failed(self):
        return tuple(row for row in self.findings if row.outcome != "pass")

    @property
    def passed(self):
        return bool(self.findings) and not self.failed and not self.missing


def _value(x):
    a = np.asarray(x)
    if not a.size or a.dtype.kind not in "buif" or not np.isfinite(a).all():
        raise ValueError("need finite nonempty real measurements")
    return a.copy()


def audit_contrasts(contrasts, encode, readout, *, required, tolerance=0.0):
    """Check ALL supplied probes plus coverage of the predeclared names.

    encode and readout must be deterministic, including any external context.
    readout returns numeric coordinates in common units, or an integer class.
    Tolerance is inclusive and only affects the readout. No relative tolerance.
    """
    names = tuple(required)
    if (not names or any(not isinstance(n, str) or not n for n in names)
            or len(names) != len(set(names))):
        raise ValueError("declare unique nonempty required probe names")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("invalid tolerance")
    def measure(x):
        raw = _value(x)
        z = _value(encode(raw.copy()))
        return raw, z, _value(readout(z.copy()))

    found = []
    seen = set()
    for p in contrasts:
        if not isinstance(p.name, str) or not p.name or p.name in seen or type(p.change) is not bool:
            raise ValueError("need unique probe names and boolean expectations")
        seen.add(p.name)
        x, z, y = measure(p.before)
        a, b, c = measure(p.after)
        if y.shape != c.shape:
            raise ValueError("readout shape changed")
        same_x, same_z, same_y = np.array_equal(x, a), np.array_equal(z, b), np.array_equal(y, c)
        if (same_x and not same_z) or (same_z and not same_y):
            raise ValueError("non-deterministic maps or unobserved side information")
        if y.dtype.kind in "bui" and c.dtype.kind in "bui":
            delta = float(np.max(np.abs(y.astype(object) - c.astype(object))))
        else:
            delta = float(np.max(np.abs(y.astype(float) - c.astype(float))))
        if not np.isfinite(delta):
            raise ValueError("nonfinite decision difference")
        outcome = "pass"
        if p.change and delta <= tol:
            outcome = ("input" if same_x else "representation" if same_z else
                       "readout" if same_y else "tolerance")
        if not p.change and delta > tol:
            outcome = "nuisance"
        found.append(Finding(p.name, outcome, same_x, same_z, same_y, delta))
    return F45Report(tuple(found), tuple(k for k in names if k not in seen))
