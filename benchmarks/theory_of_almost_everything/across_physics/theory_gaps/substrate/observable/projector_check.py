"""Replay the separate recursive-sc-urhasa demo and test the proof dependency."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile


def replay(root, reference):
    if not __debug__:
        raise ValueError("Enable Python assertions for the upstream checks")
    sys.path.insert(0, str(root.resolve()))
    runner = root / "benchmarks/oblique_discovery/run_recursive_math_to_lean4.py"
    spec = importlib.util.spec_from_file_location("demo", runner)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    emit = demo.emit_and_verify_lean4_projections
    calls = []

    def record(*args):
        calls.append(args)
        return emit(*args)

    demo.emit_and_verify_lean4_projections = record
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        demo.OUT_LEAN = tmp / "Live.lean"
        demo.OUT_JSON = tmp / "live.json"
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            demo.main()
        live = json.loads(demo.OUT_JSON.read_text())
        del live["lean_file"]
        (args,) = calls
        t2, t3, cubes, _, wires = args
        assert len(wires) == 4 and all(wires.values())
        empty = tmp / "Empty.lean"
        control = emit(t2, t3, cubes, empty, {})
        code = demo.OUT_LEAN.read_text()
        no_wires = empty.read_text()
        assert code != no_wires and code.startswith("/-")
        same = code.split("-/", 1)[1] == no_wires.split("-/", 1)[1]
        assert same and control.axioms_clean
        assert live["axioms_clean"] and live["fidelity_checks"] == "3/3"
        assert control.fidelity_checks_passed == control.fidelity_checks_total == 3
        bad = list(t2)
        bad[0] += 1
        try:
            emit(bad, t3, cubes, tmp / "Wrong.lean", wires)
        except RuntimeError as exc:
            if "Lean 4 compilation failed" not in str(exc) or "error:" not in str(exc):
                raise
        else:
            raise AssertionError("Accepted the wrong constant term")
        return dict(live=live, live_matches_reference=code == reference.read_text(),
                    fit_log=[s for s in log.getvalue().splitlines() if "Depth=" in s],
                    empty_wires_checks="3/3", identical_after_header=same,
                    wrong_T2_constant_rejected=True)


if __name__ == "__main__":
    result = replay(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(result, sort_keys=True, indent=2))
