#!/usr/bin/env python3
"""Thin Local GAME-style HTTP Predictor Adapter for Track-2 Factor-DCBE.

Follows `self-abstracting-networks/AGENTS.md` GAME interoperability guidelines:
- Strictly separates predictor (receives DNA strings ONLY, never labels/splits/strata)
  from evaluator (runs shared `evaluate_model` logic).
- Keeps transport adapter thin: delegates all inference directly to the native
  in-process C99 Factor-DCBE `DCBEModel.predict(...)` without duplicating scientific code.
- Verifies exact numerical equivalence and measures end-to-end runtime, throughput,
  and memory overhead between Native and Local GAME HTTP execution modes.
"""

from __future__ import annotations

import http.server
import json
import resource
import socketserver
import threading
import time
import urllib.request
from typing import Callable, Dict, List, Sequence, Tuple

from run_track2 import DCBEModel, pack_seqs

INT_TO_BASE = "ACGT"
BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}


def seq_ints_to_str(seq: Sequence[int]) -> str:
    return "".join(INT_TO_BASE[b] for b in seq)


def seq_str_to_ints(seq_s: str) -> List[int]:
    return [BASE_TO_INT[ch] for ch in seq_s]


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class GameFactorDCBEServer:
    """Thin localhost HTTP server exposing `GET /health` and `POST /predict`."""

    def __init__(self, model: DCBEModel, n_steps: int = 5, host: str = "127.0.0.1", port: int = 0):
        self.model = model
        self.n_steps = n_steps
        self._lock = threading.Lock()
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                # Suppress per-request stderr spam during benchmark sweeps
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "model": "factor_dcbe_tfin3d"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path != "/predict":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                seqs_field = payload.get("sequences")

                if isinstance(seqs_field, dict):
                    keys = list(seqs_field.keys())
                    seq_ints = [seq_str_to_ints(seqs_field[k]) for k in keys]
                    with server_ref._lock:
                        preds = server_ref.model.predict(
                            pack_seqs(seq_ints), len(seq_ints), n_steps=server_ref.n_steps
                        )
                    resp = {
                        "readout": payload.get("readout", "point"),
                        "predictions": {k: p for k, p in zip(keys, preds)},
                    }
                elif isinstance(seqs_field, list):
                    seq_ints = [seq_str_to_ints(s) for s in seqs_field]
                    with server_ref._lock:
                        preds = server_ref.model.predict(
                            pack_seqs(seq_ints), len(seq_ints), n_steps=server_ref.n_steps
                        )
                    resp = {
                        "readout": payload.get("readout", "point"),
                        "predictions": preds,
                    }
                else:
                    self.send_error(400, "Missing or invalid 'sequences' field")
                    return

                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = _ThreadedHTTPServer((host, port), Handler)
        self.host, self.port = self._httpd.server_address
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


class GameHttpClient:
    """Thin batched localhost HTTP client calling `POST /predict`."""

    def __init__(self, base_url: str, batch_size: int = 512, dict_payload: bool = True):
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.dict_payload = dict_payload
        self.n_requests = 0
        self.n_sequences = 0

    def predict_seqs(self, seqs_ints: Sequence[Sequence[int]]) -> List[float]:
        out: List[float] = []
        n = len(seqs_ints)
        for start in range(0, n, self.batch_size):
            chunk = seqs_ints[start:start + self.batch_size]
            if self.dict_payload:
                keys = [f"s{start + i}" for i in range(len(chunk))]
                payload = {
                    "readout": "point",
                    "sequences": {k: seq_ints_to_str(s) for k, s in zip(keys, chunk)},
                }
            else:
                payload = {
                    "readout": "point",
                    "sequences": [seq_ints_to_str(s) for s in chunk],
                }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/predict",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp_obj = json.loads(resp.read().decode("utf-8"))
            self.n_requests += 1
            self.n_sequences += len(chunk)
            if self.dict_payload:
                pmap = resp_obj["predictions"]
                out.extend(float(pmap[k]) for k in keys)
            else:
                out.extend(float(x) for x in resp_obj["predictions"])
        return out


def verify_game_equivalence(
    model: DCBEModel,
    test_seqs: Sequence[Sequence[int]],
    test_y_clean: Sequence[float],
    probes: dict,
    panel: dict,
    evaluate_fn: Callable,
    batch_size: int = 512,
) -> Dict:
    """Verify exact numerical equivalence & measure runtime/memory overhead between
    Native in-process execution and Local GAME HTTP execution on identical inputs."""
    # Build complete unique sequence benchmark batch (240 test + 4,320 SNV mutants + 24 bases)
    vep_seqs = probes["vep_seqs"]
    mut_seqs = []
    for si, pos, alt, _ in probes["vep_muts"]:
        ms = list(vep_seqs[si])
        ms[pos] = alt
        mut_seqs.append(ms)
    all_bench_seqs = list(test_seqs) + list(vep_seqs) + mut_seqs
    n_bench = len(all_bench_seqs)

    # 1. Native in-process timing & predictions
    rss_before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    native_preds = model.predict(pack_seqs(all_bench_seqs), n_bench, n_steps=5)
    native_batch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    native_metrics = evaluate_fn(
        lambda sc, n: model.predict(sc, n, n_steps=5),
        test_seqs, test_y_clean, probes, panel, model,
    )
    native_eval_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Local GAME HTTP timing & predictions
    server = GameFactorDCBEServer(model, n_steps=5).start()
    try:
        # Verify /health endpoint
        with urllib.request.urlopen(f"{server.base_url}/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health.get("status") == "ok", f"Unexpected /health response: {health}"

        client = GameHttpClient(server.base_url, batch_size=batch_size, dict_payload=True)
        t0 = time.perf_counter()
        http_preds = client.predict_seqs(all_bench_seqs)
        http_batch_ms = (time.perf_counter() - t0) * 1000.0

        # Wrap HTTP client cleanly into evaluate_fn interface (re-decoding packed ctypes int8 -> int list)
        from track2_data import SEQ_LEN

        def http_predict_adapter(seqs_c, n_seq: int) -> List[float]:
            seqs_list = [
                [int(seqs_c[i * SEQ_LEN + p]) for p in range(SEQ_LEN)]
                for i in range(n_seq)
            ]
            return client.predict_seqs(seqs_list)

        t0 = time.perf_counter()
        http_metrics = evaluate_fn(
            http_predict_adapter,
            test_seqs, test_y_clean, probes, panel, model,
        )
        http_eval_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        server.stop()

    rss_after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # 3. Verify strict numerical equivalence
    max_abs_diff = max(abs(a - b) for a, b in zip(native_preds, http_preds))
    metrics_diff = {}
    for k, v in native_metrics.items():
        if isinstance(v, (int, float)) and isinstance(http_metrics.get(k), (int, float)):
            d = abs(v - http_metrics[k])
            if d > 0.0:
                metrics_diff[k] = d
    metrics_identical = (len(metrics_diff) == 0)

    assert max_abs_diff < 1e-12, f"GAME numerical mismatch: max_abs_diff={max_abs_diff}"
    assert metrics_identical, f"GAME metric mismatch: {metrics_diff}"

    return {
        "n_bench_sequences": n_bench,
        "batch_size": batch_size,
        "http_requests_total": client.n_requests,
        "max_abs_diff": max_abs_diff,
        "tolerance": 1e-12,
        "metrics_identical": metrics_identical,
        "native_batch_ms": round(native_batch_ms, 2),
        "http_batch_ms": round(http_batch_ms, 2),
        "batch_overhead_ms": round(http_batch_ms - native_batch_ms, 2),
        "batch_overhead_ratio": round(http_batch_ms / max(1e-6, native_batch_ms), 3),
        "native_seqs_per_s": round(n_bench / max(1e-6, native_batch_ms / 1000.0), 1),
        "http_seqs_per_s": round(n_bench / max(1e-6, http_batch_ms / 1000.0), 1),
        "native_full_eval_ms": round(native_eval_ms, 2),
        "http_full_eval_ms": round(http_eval_ms, 2),
        "full_eval_overhead_ratio": round(http_eval_ms / max(1e-6, native_eval_ms), 3),
        "rss_before_kb": rss_before_kb,
        "rss_after_kb": rss_after_kb,
        "rss_delta_kb": rss_after_kb - rss_before_kb,
    }
