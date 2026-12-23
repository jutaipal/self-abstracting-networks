"""Shared Native and GAME HTTP evaluator for the four-cell VEP benchmark suite.

Design (per AGENTS.md Benchmark interoperability):
  - Predictors are strictly separated from evaluators.
  - All sequences (total sequences, background redraws, variant ref/alt pairs, and motif
    insertion pre/post pairs) are deduplicated and assigned opaque randomized IDs before
    scoring so no predictor can infer pairing, split, or causal/null status.
  - Native execution calls `predict_fn(seqs)` directly in-process (zero HTTP/JSON overhead).
  - GAME execution sends standard `POST /predict` (`readout: "point"`) JSON batches over HTTP
    (local or Apptainer container) and computes the exact same metrics in `metrics.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import numpy as np

from vep_metrics import evaluate_all_four_cells
from schema import Bundle, load_bundle, verify_bundle_integrity


def build_blinded_queries(bundle: Bundle, seed: int = 68213) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Collect unique DNA strings across all evaluation tables with randomized opaque IDs.

    Returns:
      ordered_queries: list of (opaque_id, dna_string) in deterministic shuffled order.
      seq_to_qid:      mapping dna_string -> opaque_id.
    """
    unique_seqs: list[str] = []
    seen: set[str] = set()

    def register(dna: str) -> None:
        if dna not in seen:
            seen.add(dna)
            unique_seqs.append(dna)

    for r in bundle.sequences:
        if r['split'] == 'test':
            register(r['sequence'])
    for r in bundle.redraws:
        if r.get('split') == 'test':
            register(r['sequence'])
    for r in bundle.variants:
        register(r['ref_seq'])
        register(r['alt_seq'])
    for r in bundle.insertions:
        register(r['pre_seq'])
        register(r['post_seq'])

    rng = random.Random(seed)
    order = list(range(len(unique_seqs)))
    rng.shuffle(order)

    ordered_queries: list[tuple[str, str]] = []
    seq_to_qid: dict[str, str] = {}
    for idx, pos in enumerate(order):
        qid = f'q_{idx:07d}'
        dna = unique_seqs[pos]
        ordered_queries.append((qid, dna))
        seq_to_qid[dna] = qid
    return ordered_queries, seq_to_qid


def _unpack_predictions(
    bundle: Bundle,
    seq_to_qid: dict[str, str],
    raw_preds: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Map blinded sequence predictions back into total, variant delta, and insertion delta maps."""
    seq_preds: dict[str, np.ndarray] = {}
    for r in bundle.sequences:
        if r['split'] == 'test':
            seq_preds[r['id']] = raw_preds[seq_to_qid[r['sequence']]]
    for r in bundle.redraws:
        if r.get('split') == 'test':
            seq_preds[r['id']] = raw_preds[seq_to_qid[r['sequence']]]

    var_deltas: dict[str, np.ndarray] = {}
    for r in bundle.variants:
        ref_v = raw_preds[seq_to_qid[r['ref_seq']]]
        alt_v = raw_preds[seq_to_qid[r['alt_seq']]]
        var_deltas[r['variant_id']] = alt_v - ref_v

    ins_deltas: dict[str, np.ndarray] = {}
    for r in bundle.insertions:
        pre_v = raw_preds[seq_to_qid[r['pre_seq']]]
        post_v = raw_preds[seq_to_qid[r['post_seq']]]
        ins_deltas[r['probe_id']] = post_v - pre_v

    return seq_preds, var_deltas, ins_deltas


def _game_prediction_tasks(bundle: Bundle) -> list[dict]:
    m = bundle.manifest
    return [
        dict(
            name=name,
            type='expression',
            cell_type=m['cell_type'],
            species=m['species'],
        )
        for name in bundle.output_names
    ]


def evaluate_native(
    bundle_or_path: Bundle | Path | str,
    predict_fn: Callable[[list[str]], np.ndarray],
    predictor_name: str = 'native_predictor',
    batch_size: int = 256,
    seed: int = 68213,
) -> dict:
    """Evaluate a predictor natively in-process using batched arrays (no HTTP/JSON)."""
    bundle = bundle_or_path if isinstance(bundle_or_path, Bundle) else load_bundle(bundle_or_path)
    integrity = verify_bundle_integrity(bundle)
    ordered_queries, seq_to_qid = build_blinded_queries(bundle, seed=seed)
    dim = bundle.output_dim

    t0 = time.perf_counter()
    raw_preds: dict[str, np.ndarray] = {}
    for start in range(0, len(ordered_queries), batch_size):
        chunk = ordered_queries[start:start + batch_size]
        qids = [qid for qid, _ in chunk]
        seqs = [dna for _, dna in chunk]
        arr = np.asarray(predict_fn(seqs), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape != (len(seqs), dim):
            raise ValueError(f'Expected prediction shape {(len(seqs), dim)}, got {arr.shape}')
        if not np.isfinite(arr).all():
            raise ValueError('Non-finite native prediction')
        for qid, vec in zip(qids, arr):
            raw_preds[qid] = vec
    elapsed = time.perf_counter() - t0

    seq_preds, var_deltas, ins_deltas = _unpack_predictions(bundle, seq_to_qid, raw_preds)
    scores = evaluate_all_four_cells(bundle, seq_preds, var_deltas, ins_deltas)
    return dict(
        mode='native',
        predictor_name=predictor_name,
        integrity=integrity,
        runtime_s=elapsed,
        unique_sequences=len(ordered_queries),
        throughput_seq_s=len(ordered_queries) / max(elapsed, 1e-9),
        scores=scores,
        raw=dict(seq_preds=seq_preds, var_deltas=var_deltas, ins_deltas=ins_deltas),
    )


def evaluate_game(
    bundle_or_path: Bundle | Path | str,
    url: str,
    batch_size: int = 256,
    seed: int = 68213,
    timeout: float = 600.0,
) -> dict:
    """Evaluate a predictor via GAME HTTP JSON `/predict` (`readout: "point"`)."""
    bundle = bundle_or_path if isinstance(bundle_or_path, Bundle) else load_bundle(bundle_or_path)
    integrity = verify_bundle_integrity(bundle)
    ordered_queries, seq_to_qid = build_blinded_queries(bundle, seed=seed)
    tasks = _game_prediction_tasks(bundle)
    task_names = bundle.output_names
    dim = bundle.output_dim
    endpoint = url.rstrip('/') + '/predict'

    t0 = time.perf_counter()
    raw_preds: dict[str, np.ndarray] = {}
    predictor_name = None
    task_meta = None

    for start in range(0, len(ordered_queries), batch_size):
        chunk = ordered_queries[start:start + batch_size]
        seq_map = {qid: dna for qid, dna in chunk}
        payload = {
            'readout': 'point',
            'prediction_tasks': tasks,
            'sequences': seq_map,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'Accept': 'application/json'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)

        pname = data.get('predictor_name')
        if predictor_name is not None and pname != predictor_name:
            raise ValueError(f'Predictor name changed between batches: {predictor_name} vs {pname}')
        predictor_name = pname

        returned = {t['name']: t for t in data['prediction_tasks']}
        if set(returned.keys()) != set(task_names):
            raise ValueError(f'Returned task names {set(returned.keys())} != expected {set(task_names)}')

        cur_meta = {
            name: {k: v for k, v in returned[name].items() if k != 'predictions'}
            for name in task_names
        }
        if task_meta is not None and cur_meta != task_meta:
            raise ValueError('Predictor task metadata changed between batches')
        task_meta = cur_meta

        for qid in seq_map:
            vec = np.empty(dim, dtype=np.float64)
            for j, name in enumerate(task_names):
                preds_map = returned[name]['predictions']
                if qid not in preds_map:
                    raise ValueError(f'Missing prediction for {qid} in task {name}')
                val_list = preds_map[qid]
                if not isinstance(val_list, list) or len(val_list) != 1:
                    raise ValueError(f'Expected 1-element point list for {qid}/{name}, got {val_list}')
                val = float(val_list[0])
                if not math.isfinite(val):
                    raise ValueError(f'Non-finite GAME prediction for {qid}/{name}')
                vec[j] = val
            raw_preds[qid] = vec

    elapsed = time.perf_counter() - t0
    seq_preds, var_deltas, ins_deltas = _unpack_predictions(bundle, seq_to_qid, raw_preds)
    scores = evaluate_all_four_cells(bundle, seq_preds, var_deltas, ins_deltas)
    return dict(
        mode='game_http',
        predictor_name=predictor_name or 'unknown_game_predictor',
        task_metadata=task_meta,
        integrity=integrity,
        runtime_s=elapsed,
        unique_sequences=len(ordered_queries),
        throughput_seq_s=len(ordered_queries) / max(elapsed, 1e-9),
        scores=scores,
        raw=dict(seq_preds=seq_preds, var_deltas=var_deltas, ins_deltas=ins_deltas),
    )


class GamePredictorServer:
    """Thin localhost GAME `/predict` HTTP server wrapping any Python `predict_fn`."""

    def __init__(
        self,
        predict_fn: Callable[[list[str]], np.ndarray],
        predictor_name: str = 'local_predictor',
        host: str = '127.0.0.1',
        port: int = 0,
    ) -> None:
        self.predict_fn = predict_fn
        self.predictor_name = predictor_name

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self_h) -> None:
                if self_h.path.rstrip('/') != '/predict':
                    self_h.send_error(404)
                    return
                length = int(self_h.headers.get('Content-Length', '0'))
                body = json.loads(self_h.rfile.read(length).decode('utf-8'))
                if body.get('readout') != 'point':
                    self_h.send_error(400, 'Only point readout supported')
                    return
                seq_map = body['sequences']
                qids = list(seq_map.keys())
                seqs = [seq_map[k] for k in qids]
                arr = np.asarray(predict_fn(seqs), dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr[:, None]
                tasks_req = body['prediction_tasks']
                if arr.shape != (len(seqs), len(tasks_req)):
                    self_h.send_error(400, f'Output dim mismatch: {arr.shape} vs {len(tasks_req)} tasks')
                    return
                tasks_resp = []
                for j, t in enumerate(tasks_req):
                    t_out = dict(t)
                    t_out['predictions'] = {qid: [float(arr[i, j])] for i, qid in enumerate(qids)}
                    tasks_resp.append(t_out)
                resp_bytes = json.dumps(dict(
                    predictor_name=predictor_name,
                    prediction_tasks=tasks_resp,
                )).encode('utf-8')
                self_h.send_response(200)
                self_h.send_header('Content-Type', 'application/json')
                self_h.send_header('Content-Length', str(len(resp_bytes)))
                self_h.end_headers()
                self_h.wfile.write(resp_bytes)

            def log_message(self_h, fmt, *args) -> None:
                return

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.host, self.port = self._server.server_address
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f'http://{self.host}:{self.port}'

    def __enter__(self) -> 'GamePredictorServer':
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def verify_native_game_equivalence(
    bundle_or_path: Bundle | Path | str,
    predict_fn: Callable[[list[str]], np.ndarray],
    predictor_name: str = 'equivalence_check',
    batch_size: int = 128,
    atol: float = 1e-6,
) -> dict:
    """Verify exact numerical equivalence between native and local GAME HTTP execution."""
    bundle = bundle_or_path if isinstance(bundle_or_path, Bundle) else load_bundle(bundle_or_path)
    nat = evaluate_native(bundle, predict_fn, predictor_name=predictor_name, batch_size=batch_size)
    with GamePredictorServer(predict_fn, predictor_name=predictor_name) as srv:
        gam = evaluate_game(bundle, srv.url, batch_size=batch_size)

    max_diff = 0.0
    for key in ('seq_preds', 'var_deltas', 'ins_deltas'):
        a_map = nat['raw'][key]
        b_map = gam['raw'][key]
        if set(a_map.keys()) != set(b_map.keys()):
            raise AssertionError(f'Key mismatch in {key}')
        for k in a_map:
            d = float(np.max(np.abs(a_map[k] - b_map[k])))
            if d > max_diff:
                max_diff = d

    if max_diff > atol:
        raise AssertionError(f'Native vs GAME max abs prediction diff {max_diff} > {atol}')

    # Also check serialized metric JSON equivalence on all numerical scalars.
    def _compare_dicts(a, b, path='') -> float:
        md = 0.0
        assert type(a) is type(b), f'Type mismatch at {path}: {type(a)} vs {type(b)}'
        if isinstance(a, dict):
            assert set(a.keys()) == set(b.keys()), f'Key mismatch at {path}'
            for k in a:
                md = max(md, _compare_dicts(a[k], b[k], f'{path}.{k}'))
        elif isinstance(a, float):
            md = max(md, abs(a - b))
        else:
            assert a == b, f'Value mismatch at {path}: {a} != {b}'
        return md

    max_metric_diff = _compare_dicts(nat['scores'], gam['scores'], 'scores')
    if max_metric_diff > atol:
        raise AssertionError(f'Native vs GAME max metric diff {max_metric_diff} > {atol}')

    return dict(
        task_name=bundle.manifest['task_name'],
        unique_sequences=nat['unique_sequences'],
        max_pred_diff=max_diff,
        max_metric_diff=max_metric_diff,
        native_s=nat['runtime_s'],
        game_http_s=gam['runtime_s'],
        overhead_ratio=gam['runtime_s'] / max(nat['runtime_s'], 1e-9),
        scores=nat['scores'],
    )


def save_evaluation_report(out_dir: Path, result: dict, bundle_path: Path) -> Path:
    """Persist structured JSON report (excluding large raw dicts) + provenance timestamp."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S.%f')
    task_name = result['scores']['task_name']
    run_dir = out_dir / f'{task_name}_{stamp}'
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = bundle_path / 'manifest.json'
    payload = {k: v for k, v in result.items() if k != 'raw'}
    payload['manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    payload['timestamp_utc'] = stamp
    (run_dir / 'report.json').write_text(json.dumps(payload, indent=2))
    return run_dir / 'report.json'


def main() -> None:
    parser = argparse.ArgumentParser(description='GAME HTTP evaluator for four-cell VEP benchmarks')
    parser.add_argument('host', help='GAME predictor hostname')
    parser.add_argument('port', type=int, help='GAME predictor port')
    parser.add_argument('output', type=Path, help='Output directory for evaluation report')
    parser.add_argument('--bundle', type=Path, required=True, help='Path to benchmark bundle directory')
    parser.add_argument('--batch', type=int, default=256, help='Sequences per GAME /predict request')
    args = parser.parse_args()
    res = evaluate_game(args.bundle, f'http://{args.host}:{args.port}', batch_size=args.batch)
    report_path = save_evaluation_report(args.output, res, args.bundle)
    print(f'Wrote {report_path} ({res["mode"]}, {res["unique_sequences"]} seqs, {res["runtime_s"]:.2f}s)', flush=True)


if __name__ == '__main__':
    main()
