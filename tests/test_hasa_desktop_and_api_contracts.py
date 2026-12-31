"""End-to-end integration tests for SAN P1 API contract fixes and Standalone H-ASA Desktop GUI."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
import numpy as np
import pytest


def test_p1_api_contract_fixes():
    """Verify all P1 API review fixes:
      1. SANSession.update_strategy() accepts & validates robust_loss and robust_df;
      2. ReasoningHelperAdviser F44 heavy-tail auto-adoption works end-to-end inside SANSession;
      3. make_feature_spec() enforces exact feature arity matching validate_advice_safety();
      4. MulticlassSAN exposes predict_structured() (san.core.Prediction), get_rules(), description_length();
      5. HASAOrchestrator implements san.core.Predictor (predict()) and HasRules (get_rules())."""
    from san.advisers import ReasoningHelperAdviser
    from san.core import Prediction, capabilities_of
    from san.eval import evaluate_predictor_f45
    from san.hasa import CrystalFluidConsolidator, HASAOrchestrator, MissionSpec, SymbolicASAWorker
    from san.session import MulticlassSAN, SANSession, SessionBudget, make_feature_spec

    # 1. make_feature_spec strict arity enforcement
    with pytest.raises(ValueError, match="exactly 1 index"):
        make_feature_spec("linear", [0, 1])
    with pytest.raises(ValueError, match="exactly 2 indices"):
        make_feature_spec("abs_diff", [0, 1, 2])
    with pytest.raises(ValueError, match="exactly 3 indices"):
        make_feature_spec("xor3", [0, 1])

    # 2. update_strategy accepts & validates robust_loss / robust_df
    rng = np.random.default_rng(4201)
    X = rng.normal(0.0, 1.0, size=(360, 6))
    y = 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(0.0, 0.2, size=360)
    s = SANSession(X[:200], y[:200], X[200:], y[200:], seed=42)
    st = s.update_strategy(robust_loss="student_t", robust_df=5.0)
    assert st["robust_loss"] == "student_t" and st["robust_df"] == 5.0
    st2 = s.update_strategy(robust_loss="l2")
    assert st2["robust_loss"] is None
    with pytest.raises(ValueError, match="robust_loss"):
        s.update_strategy(robust_loss="bogus")

    # 3. End-to-end ReasoningHelperAdviser F44 heavy-tail auto-adoption inside SANSession!
    X_ht = rng.normal(0.0, 1.0, size=(420, 6))
    X_ht[:6, 0] = -12.0  # heavy-tail outlier spikes
    y_ht = 1.8 * np.clip(X_ht[:, 0], -4.0, 4.0) + rng.normal(0.0, 0.2, size=420)
    s_ht = SANSession(
        X_ht[:240], y_ht[:240], X_ht[240:], y_ht[240:],
        adviser=ReasoningHelperAdviser(),
        budget=SessionBudget(max_rounds=4),
        seed=42,
    )
    ctx0 = s_ht.inspect()
    assert ctx0["max_abs_z"] > 6.0
    s_ht.step()
    assert s_ht.strategy["robust_loss"] == "student_t"
    assert s_ht.strategy["robust_df"] == 5.0

    # 4. MulticlassSAN protocol conformance (predict_structured, get_rules, description_length)
    ym = np.array(["c0", "c1", "c2"], dtype=object)[np.argmax(np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]]), axis=1)]
    mc = MulticlassSAN(X[:200], ym[:200], X[200:300], ym[200:300], budget=SessionBudget(max_rounds=3), seed=42).run()
    caps_mc = capabilities_of(mc)
    assert caps_mc["predictor"] is True and caps_mc["has_rules"] is True and caps_mc["has_description_length"] is True
    ps = mc.predict_structured(X[300:])
    assert isinstance(ps, Prediction) and ps.probs is not None and ps.probs.shape == (60, 3)
    assert len(mc.get_rules()) >= 2
    dl = mc.description_length((X[300:], ym[300:]))
    assert dl.struct_bits > 0.0 and dl.data_nll_bits is not None

    # 5. HASAOrchestrator implements san.core.Predictor + HasRules and works with evaluate_predictor_f45
    inner = SANSession(X[:180], y[:180], X[180:250], y[180:250], budget=SessionBudget(max_rounds=4), seed=42)
    orch = HASAOrchestrator(
        MissionSpec(mission_name="api_test", objective="test Predictor protocol", max_cycles=2),
        X_train=X[:180], y_train=y[:180],
        X_screen=X[180:250], y_screen=y[180:250],
        X_confirm=X[250:310], y_confirm=y[250:310],
        asa_worker=SymbolicASAWorker(inner, rounds_per_dispatch=3),
        consolidator=CrystalFluidConsolidator(),
    )
    orch.run()
    caps_o = capabilities_of(orch)
    assert caps_o["predictor"] is True and caps_o["has_rules"] is True
    p_o = orch.predict(X[310:])
    assert isinstance(p_o, Prediction) and len(p_o.mean) == 50
    ev_o = evaluate_predictor_f45(orch, X[310:], y[310:])
    assert ev_o["r2"] > 0.90


def test_hasa_desktop_gui_end_to_end_server():
    """Full end-to-end localhost HTTP+JSON test of the Standalone H-ASA Desktop GUI."""
    from apps.hasa_desktop import HASADesktopServer
    from apps.hasa_desktop.launcher import run_smoke_test

    # 1. Built-in CLI smoke test (exact entrypoint used by Windows & macOS CI binaries)
    assert run_smoke_test() == 0

    # 2. Full interactive HTTP API test (CSRF guard, CSV upload w/ NaN, step, checkpoint/rollback,
    #    JSON save/load, multiclass, heavy-tail F44, predict, SVG plot rendering)
    srv = HASADesktopServer(host="127.0.0.1", port=0)
    url = srv.start()
    try:
        def _post(path: str, payload: dict, *, send_token: bool = True) -> dict:
            headers = {"Content-Type": "application/json"}
            if send_token:
                headers["X-HASA-Token"] = srv.token
            req = urllib.request.Request(
                url.rstrip("/") + path,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # CSRF token enforcement
        with pytest.raises(urllib.error.HTTPError) as ei:
            _post("/api/preset", {"preset_id": "ising_quadratic"}, send_token=False)
        assert ei.value.code == 403

        # Custom CSV upload with missing value (NaN)
        rng = np.random.default_rng(88)
        lines = ["a,b,c,y"]
        for i in range(420):
            a, b, c = rng.uniform(-2, 2, size=3)
            yv = 1.5 * a - 1.2 * (b ** 2) + rng.normal(0, 0.06)
            a_str = "" if i == 5 else f"{a:.5f}"
            lines.append(f"{a_str},{b:.5f},{c:.5f},{yv:.5f}")
        ds = _post("/api/csv", {"csv_text": "\n".join(lines), "dataset_name": "toy_nan.csv"})
        assert ds["has_dataset"] is True and ds["task_type"] == "regression"

        # Step 1 round -> checkpoint -> run -> rollback -> export/import JSON -> predict
        r1 = _post("/api/step", {"config": {"engine_mode": "san_session", "max_rounds": 8}})
        assert r1["round_idx"] == 1
        ck = _post("/api/checkpoint", {"label": "after_r1"})
        assert "after_r1" in ck["checkpoints"]
        r_full = _post("/api/run", {"config": {"engine_mode": "san_session", "max_rounds": 8}})
        assert r_full["test_metrics"]["r2"] > 0.90
        assert "<svg" in r_full["svg_plot"]

        pred = _post("/api/predict", {"rows": [[1.0, 0.5, 0.0], [-1.0, 1.0, 0.2]]})
        assert len(pred["mean"]) == 2 and len(pred["std"]) == 2

        exported = _post("/api/export_session", {})
        reimported = _post("/api/import_session", {"session_json": exported["session_json"]})
        assert reimported["test_metrics"]["r2"] == pytest.approx(r_full["test_metrics"]["r2"], abs=1e-9)

        rb = _post("/api/rollback", {"checkpoint_id": "after_r1"})
        assert rb["round_idx"] == 1

        # Multiclass preset
        ds_mc = _post("/api/preset", {"preset_id": "multiclass_shapes"})
        assert ds_mc["task_type"] == "multiclass"
        res_mc = _post("/api/run", {"config": {"engine_mode": "auto", "max_rounds": 5}})
        assert res_mc["engine_mode"] == "multiclass" and res_mc["test_metrics"]["accuracy"] > 0.75

        # Heavy-tail F44 preset auto-adopts student_t via ReasoningHelperAdviser!
        ds_ht = _post("/api/preset", {"preset_id": "heavy_tail_f44"})
        assert ds_ht["heavy_tail"]["heavy_tail"] is True
        res_ht = _post("/api/run", {"config": {"engine_mode": "san_session", "use_reasoning_helper": True, "max_rounds": 6}})
        assert res_ht["strategy"]["robust_loss"] == "student_t"
    finally:
        srv.stop()


def test_hasa_desktop_external_compute_and_local_switch():
    """Verify Windows/macOS Desktop GUI can authenticate to an External Compute Server,
    offload SANSession/HASAOrchestrator execution there, and switch cleanly back to Local."""
    from apps.hasa_desktop import HASADesktopServer

    desktop = HASADesktopServer(host="127.0.0.1", port=0)
    remote = HASADesktopServer(host="127.0.0.1", port=0, token="remote-secret-xyz", enable_cors=True)
    d_url = desktop.start()
    r_url = remote.start()
    try:
        def _post(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                d_url.rstrip("/") + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-HASA-Token": desktop.token},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return int(resp.status), json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return int(exc.code), json.loads(exc.read().decode("utf-8"))

        # 1. Wrong remote token rejected cleanly with 403
        st_bad, _ = _post("/api/compute_target", {
            "mode": "remote", "remote_url": r_url.rstrip("/"), "remote_token": "wrong-token",
        })
        assert st_bad == 403 and desktop.remote_url is None

        # 2. Valid remote token connects and executes on external compute node (NOT local backend!)
        st_ok, conn = _post("/api/compute_target", {
            "mode": "remote", "remote_url": r_url.rstrip("/"), "remote_token": "remote-secret-xyz",
        })
        assert st_ok == 200 and conn["compute_mode"] == "remote"

        st_p, ds_r = _post("/api/preset", {"preset_id": "ising_quadratic"})
        assert st_p == 200 and ds_r["dataset_name"] == "Ising Even Quadratic"
        assert desktop.backend.dataset_name == ""  # local untouched!
        assert remote.backend.dataset_name == "Ising Even Quadratic"  # ran on external compute!

        st_run, res_r = _post("/api/run", {"config": {"engine_mode": "san_session", "max_rounds": 8}})
        assert st_run == 200 and res_r["test_metrics"]["r2"] > 0.90

        # 3. Switch cleanly back to local compute and run a different dataset locally
        st_loc, loc_res = _post("/api/compute_target", {"mode": "local"})
        assert st_loc == 200 and loc_res["compute_mode"] == "local"
        st_lp, _ = _post("/api/preset", {"preset_id": "binary_minigo"})
        assert st_lp == 200 and desktop.backend.dataset_name == "Binary Win {0,1}"
        assert remote.backend.dataset_name == "Ising Even Quadratic"  # remote isolated!
    finally:
        desktop.stop()
        remote.stop()

