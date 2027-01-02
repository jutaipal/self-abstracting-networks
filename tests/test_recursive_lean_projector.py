"""Regression tests with real fitted models. No coefficient or target input to Lean."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np

from san.recursive_universal import GraphLanVM
from san.recursive_universal.lean_projector import (
    CertificateRejected,
    emit_and_verify_lean4_projections as certify,
)


def change_node(graph, node, **kw):
    nodes = graph.nodes.copy()
    nodes[node.nid] = replace(node, **kw)
    return replace(graph, nodes=nodes)


def exercise(output):
    output.mkdir(parents=True, exist_ok=True)
    audit = {"valid": {}, "rejected": {}, "input_errors": {}}

    def check(name, vm, graph, batch):
        certified = certify(vm.engine, graph, batch, output / (name + ".lean"))
        audit["valid"][name] = dict(wire=graph.to_compact_wire(), **certified)

    def reject(name, vm, bad, batch, *, malformed=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Rejected.lean"
            try:
                certify(vm.engine, bad, batch, path)
            except CertificateRejected as exc:
                # A numeric tolerance failure or a Lean tool error is not evidence
                # that the kernel refused to identify the two programs.
                msg = str(exc)
                assert not malformed and "application type mismatch" in msg, msg[:250]
                assert "⟨rfl, rfl⟩" in msg and "projected exported" in msg, msg[:400]
                audit["rejected"][name] = msg.splitlines()[0]
            except ValueError as exc:
                assert malformed, str(exc)
                audit["input_errors"][name] = str(exc)
            else:
                raise AssertionError(f"Accepted mutation: {name}")
            assert not path.exists()

    # Independent training and test seeds. The two low-order terms allow
    # discovery of the factors before their recursive interaction.
    rng = np.random.default_rng(413)
    x = rng.choice([-1., 1.], (1200, 6))
    a, b = x[:, 0] * x[:, 1], x[:, 2] * x[:, 3]
    y = 0.9*a + 0.8*b + 1.4*a*b + rng.normal(0, .25, len(x))
    vm = GraphLanVM(seed=4)
    g, rep = vm.execute_solver_graph(x, y, "nested")
    assert rep.detected_depth == 3
    assert any(s.kind == "recursive_prod" for s in rep.accepted_seams)
    assert (g.intercept,) + g.weights == tuple(vm.engine._beta)
    probe_rng = np.random.default_rng(719)
    fresh = probe_rng.normal(size=(11, 6))
    fresh[0, :2] = [-1e4, 1e4]  # exercise both clip bounds
    gate = next(n for n in g.nodes if n.op == "G")
    idx = g.nodes[gate.args[0]].args[0]
    mu, sd, _, _ = g.whitening[idx]
    fresh[1, idx] = mu + sd*gate.param  # threshold tie
    check("Nested", vm, g, fresh)
    audit["depth"] = rep.detected_depth
    audit["seams"] = [dict(kind=s.kind, cols=list(map(int, s.cols))) for s in rep.accepted_seams]

    w = g.weights
    perturbed = (float(np.nextafter(w[0], np.inf)),) + w[1:]
    assert abs(w[0] - perturbed[0]) < 1e-15
    reject("one_ulp_weight", vm, replace(g, weights=perturbed), fresh)
    reject("old_four_decimal_weights", vm, replace(g, weights=tuple(round(v, 4) for v in w)), fresh)
    reject("intercept", vm, replace(g, intercept=g.intercept + 1.), fresh)
    reject("gate_threshold", vm, change_node(g, gate, param=gate.param + 0.25), fresh)
    reject("opcode", vm, change_node(g, gate, op="Q", param=0.), fresh)
    node = next(n for n in g.nodes if n.op == "*" and all(g.nodes[i].op == "*" for i in n.args))
    reject("recursive_edge", vm, change_node(g, node, args=(node.args[0],)*2), fresh)
    out = g.nodes[-1]
    reject("output_order", vm, change_node(g, out, args=out.args[::-1]), fresh)
    scales = list(g.whitening)
    scales[0] = (scales[0][0]+1., *scales[0][1:])
    reject("preprocessing", vm, replace(g, whitening=tuple(scales)), fresh)
    reject("bad_index", vm, change_node(g, g.nodes[0], args=(x.shape[1],)), fresh)
    reject("missing_weight", vm, replace(g, weights=w[:-1]), fresh)
    reject("missing_output", vm, replace(g, nodes=g.nodes[:-1]), fresh, malformed=True)
    reject("unknown_op", vm, change_node(g, gate, op="Z", param=0.), fresh, malformed=True)
    reject("nonfinite", vm, replace(g, intercept=float("nan")), fresh, malformed=True)

    rng = np.random.default_rng(6)
    x = rng.normal(size=(700, 5))
    y = 2*np.cos(2*np.pi*1.25*x[:, 0]) + rng.normal(0, .2, len(x))
    vm = GraphLanVM(seed=6)
    wave, _ = vm.execute_solver_graph(x, y, "wave")
    assert {"C", "N"} <= {n.op for n in wave.nodes}
    probe = probe_rng.normal(size=(9, 5))
    check("Wave", vm, wave, probe)
    cos = next(n for n in wave.nodes if n.op == "C")
    reject("frequency", vm, change_node(wave, cos, param=cos.param + 0.1), probe)
    constant, _ = vm.execute_solver_graph(x, np.full(len(x), 3.25), "constant")
    assert not constant.nodes
    check("Constant", vm, constant, probe)
    reject("stale_after_refit", vm, wave, probe)

    # A shallow sparse fit leaves a quadratic residual for the optional tail.
    rng = np.random.default_rng(19)
    x = rng.normal(size=(600, 4))
    y = x[:, 0] + .65*x[:, 0]*x[:, 3] - .75*x[:, 2]**2 + .3*x[:, 1] + rng.normal(0, .15, len(x))
    vm = GraphLanVM(seed=44, enable_l2_tail=True, max_depth=1)
    hybrid, report = vm.execute_solver_graph(x, y, "hybrid")
    assert report.l2_tail_active and hybrid.tail_cols == 4 and len(hybrid.tail_beta) == 15
    probe = probe_rng.normal(size=(8, 4))
    check("Hybrid", vm, hybrid, probe)
    reject("dropped_tail", vm, replace(hybrid, tail_cols=0, tail_beta=()), probe)
    changed = hybrid.tail_beta[:-1] + (hybrid.tail_beta[-1]+.1,)
    reject("tail_weight", vm, replace(hybrid, tail_beta=changed), probe)

    (output / "mutations.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def test_recursive_projection():
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = exercise(parser.parse_args().output)
    print({key: len(result[key]) for key in ("valid", "rejected", "input_errors")})
