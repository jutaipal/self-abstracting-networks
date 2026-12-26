#!/usr/bin/env python3
"""Temporal review of WHAT vs HOW change over git history.

Measures whether a repository exhibits timescale separation (WHAT stabilises
while HOW turns over), goalpost drift (WHAT mutates at the same rate as HOW),
or method lock-in (HOW stops changing while RESULTS stagnate).

Pure Python standard library. Run from the repository root:
    python3 review/temporal_review.py
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

LAYERS = ("WHAT", "HOW_THEORY", "HOW_PRACTICE", "RESULTS")
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")


def run_git(repo: Path, args: list[str]) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    return res.stdout


def classify_path(path: str, rules: dict[str, list[str]]) -> str | None:
    if path.startswith("review/"):
        return None
    for layer in LAYERS:
        for pattern in rules.get(layer, []):
            if fnmatch.fnmatch(path, pattern):
                return layer
    return None


def tokens_for_commit_layer(
    repo: Path, commit: str, rules: dict[str, list[str]]
) -> dict[str, set[str]]:
    tree_out = run_git(repo, ["ls-tree", "-r", "--name-only", commit])
    layer_tokens: dict[str, set[str]] = {layer: set() for layer in LAYERS}
    for rel_path in tree_out.splitlines():
        layer = classify_path(rel_path, rules)
        if layer is None:
            continue
        # Only tokenise text-like files; skip large binaries/checksums
        if rel_path.endswith((".png", ".pdf", ".svg", ".gz", ".zip")):
            continue
        content = run_git(repo, ["show", f"{commit}:{rel_path}"])
        layer_tokens[layer].update(t.lower() for t in TOKEN_RE.findall(content))
    return layer_tokens


def jaccard_drift(prev: set[str], curr: set[str]) -> float:
    if not prev and not curr:
        return 0.0
    union = prev | curr
    if not union:
        return 0.0
    return 1.0 - (len(prev & curr) / len(union))


def parse_commit_churn(
    repo: Path, commit: str, rules: dict[str, list[str]]
) -> tuple[dict[str, int], dict[str, int]]:
    out = run_git(repo, ["show", "--numstat", "--format=", commit])
    churn = {layer: 0 for layer in LAYERS}
    files_touched = {layer: 0 for layer in LAYERS}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        added, deleted, path = parts[0], parts[1], parts[2]
        # Handle rename syntax like "old => new"
        if " => " in path:
            path = path.split(" => ")[-1].strip("}")
        layer = classify_path(path, rules)
        if layer is None:
            continue
        a = int(added) if added.isdigit() else 0
        d = int(deleted) if deleted.isdigit() else 0
        churn[layer] += a + d
        files_touched[layer] += 1
    return churn, files_touched


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    review_dir = repo / "review"
    rules_path = review_dir / "layer_rules.json"
    rules = json.loads(rules_path.read_text(encoding="utf-8"))

    log_out = run_git(
        repo, ["log", "--reverse", "--date=short", "--format=%H\t%ad\t%s"]
    )
    commits = [
        line.split("\t", 2) for line in log_out.splitlines() if line.strip()
    ]

    prev_tokens: dict[str, set[str]] = {layer: set() for layer in LAYERS}
    rows: list[dict[str, object]] = []
    daily_churn: dict[str, dict[str, int]] = defaultdict(
        lambda: {layer: 0 for layer in LAYERS}
    )
    daily_commits: dict[str, int] = defaultdict(int)

    for idx, (sha, date, subject) in enumerate(commits, start=1):
        churn, touched = parse_commit_churn(repo, sha, rules)
        curr_tokens = tokens_for_commit_layer(repo, sha, rules)

        drifts = {
            layer: (
                0.0
                if idx == 1
                else jaccard_drift(prev_tokens[layer], curr_tokens[layer])
            )
            for layer in LAYERS
        }
        prev_tokens = curr_tokens

        how_churn = churn["HOW_THEORY"] + churn["HOW_PRACTICE"]
        what_churn = churn["WHAT"]
        sep_ratio = (
            round(how_churn / what_churn, 3)
            if what_churn > 0
            else (float("inf") if how_churn > 0 else 0.0)
        )

        rows.append(
            {
                "idx": idx,
                "date": date,
                "commit": sha[:7],
                "what_churn": what_churn,
                "how_theory_churn": churn["HOW_THEORY"],
                "how_practice_churn": churn["HOW_PRACTICE"],
                "results_churn": churn["RESULTS"],
                "how_to_what_ratio": sep_ratio,
                "what_jaccard_drift": round(drifts["WHAT"], 4),
                "how_theory_jaccard_drift": round(drifts["HOW_THEORY"], 4),
                "how_practice_jaccard_drift": round(drifts["HOW_PRACTICE"], 4),
                "what_vocab": len(curr_tokens["WHAT"]),
                "how_vocab": len(
                    curr_tokens["HOW_THEORY"] | curr_tokens["HOW_PRACTICE"]
                ),
                "subject": subject.replace("\t", " "),
            }
        )

        daily_commits[date] += 1
        for layer in LAYERS:
            daily_churn[date][layer] += churn[layer]

    ledger_path = review_dir / "REVIEW_LEDGER.tsv"
    cols = [
        "idx",
        "date",
        "commit",
        "what_churn",
        "how_theory_churn",
        "how_practice_churn",
        "results_churn",
        "how_to_what_ratio",
        "what_jaccard_drift",
        "how_theory_jaccard_drift",
        "how_practice_jaccard_drift",
        "what_vocab",
        "how_vocab",
        "subject",
    ]
    lines = ["\t".join(cols)]
    for r in rows:
        lines.append("\t".join(str(r[c]) for c in cols))
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Summary statistics (overall and second-half vs first-half)
    total = {
        layer: sum(daily_churn[d][layer] for d in daily_churn)
        for layer in LAYERS
    }
    mid = max(1, len(rows) // 2)
    first_half = rows[:mid]
    second_half = rows[mid:]

    def half_summary(subset: list[dict[str, object]]) -> dict[str, float]:
        w_ch = sum(int(r["what_churn"]) for r in subset)
        h_ch = sum(
            int(r["how_theory_churn"]) + int(r["how_practice_churn"])
            for r in subset
        )
        res_ch = sum(int(r["results_churn"]) for r in subset)
        w_dr = sum(float(r["what_jaccard_drift"]) for r in subset)
        h_dr = sum(
            float(r["how_theory_jaccard_drift"])
            + float(r["how_practice_jaccard_drift"])
            for r in subset
        )
        return {
            "commits": len(subset),
            "what_churn": w_ch,
            "how_churn": h_ch,
            "results_churn": res_ch,
            "how_to_what_churn": round(h_ch / max(1, w_ch), 3),
            "what_drift_sum": round(w_dr, 4),
            "how_drift_sum": round(h_dr, 4),
        }

    h1 = half_summary(first_half)
    h2 = half_summary(second_half)

    daily_rows = []
    for d in sorted(daily_churn):
        dc = daily_churn[d]
        how_d = dc["HOW_THEORY"] + dc["HOW_PRACTICE"]
        ratio_d = (
            f"{how_d / dc['WHAT']:.2f}"
            if dc["WHAT"] > 0
            else ("inf" if how_d > 0 else "0.00")
        )
        daily_rows.append(
            f"| {d} | {daily_commits[d]} | {dc['WHAT']} | {dc['HOW_THEORY']} | "
            f"{dc['HOW_PRACTICE']} | {dc['RESULTS']} | {ratio_d} |"
        )

    total_how = total["HOW_THEORY"] + total["HOW_PRACTICE"]
    overall_ratio = (
        f"{total_how / total['WHAT']:.2f}" if total["WHAT"] > 0 else "inf"
    )

    md = f"""# Temporal Review: Measuring Change in *What* vs. *How* Over Time

Generated by `python3 review/temporal_review.py` from git history (`{len(rows)}` commits, `{rows[0]['date']}` to `{rows[-1]['date']}`). Full commit-level measurements live in [REVIEW_LEDGER.tsv](REVIEW_LEDGER.tsv); file-to-layer mapping lives in [layer_rules.json](layer_rules.json).

## 1. What is being measured (and why)

Under command by intent (Moltke, 1871), a real level boundary requires **timescale separation** across hierarchical levels (Simon, 1962):
- **Healthy separation:** *What* (objectives, criteria, constraints) converges and stabilises, while *How* (theories, prototypes, experiments) turns over as methods are tested and replaced (`churn(HOW) / churn(WHAT)` rises over time; `drift(WHAT)` falls).
- **Goalpost drift:** *What* keeps mutating at the same rate as *How* after the initial framing phase.
- **Method lock-in:** *How* stops changing while *Results* stagnate.

## 2. Daily trajectory

| Date | Commits | WHAT churn | HOW (theory) churn | HOW (practice) churn | RESULTS churn | HOW / WHAT ratio |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(daily_rows)}

**Totals:** `WHAT = {total['WHAT']}` lines, `HOW_THEORY = {total['HOW_THEORY']}` lines, `HOW_PRACTICE = {total['HOW_PRACTICE']}` lines, `RESULTS = {total['RESULTS']}` lines (overall `HOW / WHAT = {overall_ratio}`).

## 3. Early vs. recent half (timescale-separation check)

| Window | Commits | WHAT churn | HOW churn | RESULTS churn | HOW/WHAT churn | Cumulative WHAT Jaccard drift | Cumulative HOW Jaccard drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| First half (`#1–{mid}`) | {h1['commits']} | {h1['what_churn']} | {h1['how_churn']} | {h1['results_churn']} | {h1['how_to_what_churn']} | {h1['what_drift_sum']} | {h1['how_drift_sum']} |
| Second half (`#{mid+1}–{len(rows)}`) | {h2['commits']} | {h2['what_churn']} | {h2['how_churn']} | {h2['results_churn']} | {h2['how_to_what_churn']} | {h2['what_drift_sum']} | {h2['how_drift_sum']} |

## 4. Methodological caveats (anti-F35 / F42)

- **Bootstrap confound:** Early repository history naturally has high *What* churn while objectives are first written down; timescale separation is only meaningful across sustained post-bootstrap cycles.
- **File-level granularity:** A file like `README.md` mixes stable objectives with rolling status summaries, so `WHAT` churn is an upper bound on true objective drift.
- **Lexical vs. semantic drift:** Jaccard vocabulary drift detects new concepts and removed terms, not subtle logical inversions with identical words; pair it with periodic human/reviewer audits of falsifiers and negative results.

## 5. Re-running on future dates

Re-run `python3 review/temporal_review.py` after new research cycles and commit the updated `REVIEW_LEDGER.tsv` and `TEMPORAL_REVIEW.md` on the `review` branch to track whether *What* is stabilising and *How* is turning over cleanly.
"""
    (review_dir / "TEMPORAL_REVIEW.md").write_text(md, encoding="utf-8")
    print(f"Wrote {ledger_path} ({len(rows)} commits) and {review_dir / 'TEMPORAL_REVIEW.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
