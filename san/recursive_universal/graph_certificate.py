"""Certify an exported GraphProgram against a separate, live fitted solver."""
from __future__ import annotations

import json
import operator
from pathlib import Path
import struct
import subprocess

import numpy as np

from .graphlan import GraphProgram
from .solver import RecursiveSCurHASA


class CertificateRejected(ValueError):
    """Lean could not identify a common model or the executable probe failed."""


def _word(x):
    if not np.isfinite(float(x)):
        raise ValueError("Expected a finite binary64 value")
    return str(struct.unpack(">Q", struct.pack(">d", float(x)))[0])


def _nat(x):
    i = operator.index(x)
    if i < 0:
        raise ValueError("Negative index")
    return str(i)


def _list(items):
    return "[" + ", ".join(items) + "]"


def _scale(row):
    mu, sd, lo, hi = row
    if sd <= 0 or lo > hi:
        raise ValueError("Invalid standardization")
    return "⟨" + ", ".join(map(_word, (mu, sd, lo, hi))) + "⟩"


def _fit_literal(engine):
    # Read the actual predictor, never report strings or compiled graph data.
    if engine._beta is None or engine._whiten_params is None:
        raise ValueError("Solver is not fitted")
    d = engine._n_raw_features
    if any(len(x) != d for x in engine._whiten_params):
        raise ValueError("Inconsistent fitted width")
    scales = _list(_scale(tuple(x[i] for x in engine._whiten_params)) for i in range(d))
    kinds = {"linear": ("linear", 1), "quad": ("quad", 1), "prod": ("product", 2),
             "recursive_prod": ("product", 2), "sign_gate": ("signGate", 2),
             "dual_cos": ("dualCos", 1), "dual_sin": ("dualSin", 1)}
    seams = []
    for s in engine._accepted_seams:
        if s.kind not in kinds or len(s.cols) != kinds[s.kind][1]:
            raise ValueError("Unknown or malformed fitted seam")
        args = list(map(_nat, s.cols))
        if s.kind in ("sign_gate", "dual_cos", "dual_sin"):
            args.append(_word(s.param))
        seams.append("." + kinds[s.kind][0] + " " + " ".join(args))
    beta2 = () if engine._l2_tail_beta is None else engine._l2_tail_beta
    tail = "⟨" + _nat(engine._l2_tail_cols) + ", " + _list(map(_word, beta2)) + "⟩"
    return "⟨" + ", ".join((scales, tail, _list(seams), _list(map(_word, engine._beta)))) + "⟩"


def _graph_literal(graph):
    if graph.macros:
        raise ValueError("Expand macros before certification")
    ops = {"I": ("input", 1), "Q": ("square", 1), "*": ("mul", 2),
           "G": ("gate", 1), "C": ("cosine", 1), "N": ("sine", 1)}
    code, outputs = [], ()
    for i, n in enumerate(graph.nodes):
        if operator.index(n.nid) != i or n.weight != 0:
            raise ValueError("Expected contiguous nodes and weights on the readout only")
        if n.op not in ("C", "N", "G") and n.param != 0:
            raise ValueError("Unexpected node parameter")
        if n.op == "OUT" and i == len(graph.nodes)-1:
            outputs = n.args
            continue
        if n.op not in ops or len(n.args) != ops[n.op][1]:
            raise ValueError("Unknown or malformed GraphLan operation")
        args = list(map(_nat, n.args))
        if n.op in ("C", "N", "G"):
            args.append(_word(n.param))
        code.append("." + ops[n.op][0] + " " + " ".join(args))
    if graph.nodes:
        if not outputs:
            raise ValueError("Missing output")
        # The source compiler drops dead nodes. Reject unaccounted instructions.
        used = set(outputs)
        for n in reversed(graph.nodes[:-1]):
            if n.nid not in used:
                raise ValueError("Dead instruction")
            if n.op != "I":
                used.update(n.args)
    residual = "⟨" + _nat(graph.tail_cols) + ", " + _list(map(_word, graph.tail_beta)) + "⟩"
    fields = (_list(map(_scale, graph.whitening)), residual, _list(code), _list(map(_nat, outputs)),
              _word(graph.intercept), _list(map(_word, graph.weights)))
    return "⟨" + ", ".join(fields) + "⟩"


def _certificate(engine, graph, batch):
    # Only numeric literals and fixed constructors enter the Lean source.
    base = Path(__file__).with_name("GraphCertificate.lean").read_text(encoding="utf8")
    words = _list(_list(map(_word, row)) for row in batch)
    return base + f"""
open RecursiveCertificate
def sourceFit : Fit := {_fit_literal(engine)}
def exported : Graph := {_graph_literal(graph)}

theorem learnedGraph : Certified sourceFit exported := by
  exact ⟨_, rfl, rfl⟩

theorem samePrediction (xs : Batch) :
    (fitted sourceFit).bind (fun m => predict m xs) =
    (projected exported).bind (fun m => predict m xs) :=
  allBatches learnedGraph xs

#print axioms learnedGraph
#print axioms samePrediction
#eval probe exported {words}
"""


def emit_and_verify_graph(engine: RecursiveSCurHASA, graph: GraphProgram,
                          X: np.ndarray, out_path: Path | None = None) -> dict:
    """Check exact model identity, then replay a nonempty batch against predict.

    Call before refitting the engine. The input is the fitted state and the
    actual GraphProgram, never a display wire, training target or polynomial.
    On failure raise without writing a new certificate.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not len(X) or X.shape[1] != engine._n_raw_features:
        raise ValueError("Invalid probe shape")
    source = _certificate(engine, graph, X)
    proc = subprocess.run(["lean", "-DwarningAsError=true", "--stdin"], input=source,
                          text=True, capture_output=True, timeout=90)
    if proc.returncode:
        msg = proc.stdout + proc.stderr
        if "application type mismatch" in msg and "⟨rfl, rfl⟩" in msg:
            raise CertificateRejected(msg)
        raise RuntimeError(msg)
    reports = proc.stdout.strip().splitlines()
    if (len(reports) < 3 or reports[0] != "'learnedGraph' does not depend on any axioms"
            or reports[1] not in {"'samePrediction' does not depend on any axioms",
                                  "'samePrediction' depends on axioms: [propext, Classical.choice]"}):
        raise RuntimeError(f"Unexpected axiom report: {reports[:2]}")
    bits = json.loads(" ".join(reports[2:]))
    ys = np.array([struct.unpack(">d", struct.pack(">Q", w))[0] for w in bits])
    ref = engine.predict(X)
    if (ys.shape != ref.shape or not np.isfinite(ys).all() or not np.isfinite(ref).all()
            or not np.allclose(ys, ref, rtol=1e-11, atol=1e-10)):
        raise CertificateRejected(f"Executable mismatch: Lean {ys!r}, solver {ref!r}")
    if out_path is not None:
        Path(out_path).write_text(source, encoding="utf8")
    return dict(kernel=reports[:2], rows=len(X), max_abs_error=float(np.max(abs(ys-ref))),
                lean=ys.tolist(), solver=ref.tolist())
