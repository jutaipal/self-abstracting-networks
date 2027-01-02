#!/usr/bin/env python3
"""
Reproducible evaluation of SANA (`hierarchical_graph_signature`, Depths 1..6)
on the official GraphPKU/BREC 400-pair expressivity benchmark + 400 Reliability
isomorphic pairs (`Non-GNNs/brec_nonGNN.npy`).

Signed: Kael (using SANA / GraphLanVM / SAN)
Zero PyTorch, zero GPU, zero training — pure NumPy permutation-invariant seams.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np

from san.recursive_universal.graph_equiv import hierarchical_graph_signature

PART_DICT = {
    "Basic": (0, 60),
    "Regular": (60, 160),
    "Extension": (160, 260),
    "CFI": (260, 360),
    "4-Vertex_Condition": (360, 380),
    "Distance_Regular": (380, 400),
    "Reliability": (400, 800),
}


def evaluate_brec(npy_path: Path, max_depth: int = 6) -> dict:
    data = np.load(str(npy_path), allow_pickle=True)
    summary = {}
    for depth in range(1, max_depth + 1):
        t0 = time.perf_counter()
        total_400 = 0
        rel_fp = 0
        parts = {}
        for pname, (lo, hi) in PART_DICT.items():
            cnt = 0
            for idx in range(lo, hi):
                A1 = nx.to_numpy_array(data[idx][0], dtype=np.int32)
                A2 = nx.to_numpy_array(data[idx][1], dtype=np.int32)
                if hierarchical_graph_signature(A1, depth=depth) != hierarchical_graph_signature(A2, depth=depth):
                    cnt += 1
            parts[pname] = {"separated": cnt, "total": hi - lo}
            if pname == "Reliability":
                rel_fp = cnt
            else:
                total_400 += cnt
        dt = round(time.perf_counter() - t0, 2)
        summary[f"depth_{depth}"] = {
            "total_400": total_400,
            "accuracy_pct": round(100.0 * total_400 / 400.0, 2),
            "reliability_fp_400": rel_fp,
            "elapsed_sec": dt,
            "parts": parts,
        }
        print(
            f"SANA Depth {depth}: {total_400}/400 ({100*total_400/400:.1f}%) | "
            f"Reliability FP: {rel_fp}/400 | {dt:.2f}s | "
            + " ".join(f"{k}={v['separated']}/{v['total']}" for k, v in parts.items() if k != "Reliability")
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brec-npy", type=Path, default=Path("/tmp/brec_eval/Non-GNNs/brec_nonGNN.npy"))
    parser.add_argument("--out", type=Path, default=Path("results/official_brec400_sana.json"))
    args = parser.parse_args()
    res = evaluate_brec(args.brec_npy, max_depth=6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved official BREC-400 results to {args.out}")


if __name__ == "__main__":
    main()
