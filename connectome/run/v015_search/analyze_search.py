"""Aggregate and analyse autoseed_graph v0.1.5 connectome vs RNN search results:
- C. elegans bio vs 6 matched whole-worm RNNs
- Larval Drosophila Left vs Right bilateral replication (peaks vs shoulders, max_step=1 vs 2)
- Larval Drosophila early & higher subcircuits vs 6 matched trained RNNs
- Whole larval Drosophila connectome and Graph-PWM conservation summaries
"""
import json
from pathlib import Path

OUT_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/connectome_v015_search")


def load_if_exists(name):
    p = OUT_DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def sig_of(m):
    """Graph-independent canonical signature using label names + flat adjacency."""
    labs = tuple(m.get("key_lab_names") or m.get("key_lab"))
    return (labs, tuple(m["key_adj"]))


def level_map(res):
    out = {}
    for ks, v in res["levels"].items():
        k = int(ks)
        out[k] = {sig_of(m): m for m in v["motifs"]}
    return out


def summarize_run(res):
    by_k = {int(k): v["n_selected"] for k, v in res["levels"].items() if v["n_selected"]}
    tot = sum(by_k.values())
    sh = sum(v["n_shoulders"] for v in res["levels"].values())
    pk = sum(v["n_peaks"] for v in res["levels"].values())
    max_k = max(by_k, default=0)
    return dict(
        name=res["name"], n=res["n_nodes"], e=res["n_edges"], step=res["max_step"],
        grow_sec=res["grow_sec"], max_k=max_k, total=tot, peaks=pk, shoulders=sh, by_k=by_k,
    )


def compare_step1_vs_step2(r1, r2):
    m1, m2 = level_map(r1), level_map(r2)
    out = {}
    for k in sorted(set(m1) | set(m2)):
        s1, s2 = set(m1.get(k, {})), set(m2.get(k, {}))
        only2 = [m2[k][s] for s in sorted(s2 - s1, key=lambda x: -m2[k][x]["residual"])]
        only1 = [m1[k][s] for s in sorted(s1 - s2, key=lambda x: -m1[k][x]["residual"])]
        out[k] = {
            "n_step1": len(s1),
            "n_step2": len(s2),
            "n_shared": len(s1 & s2),
            "n_new_in_step2": len(only2),
            "n_only_in_step1": len(only1),
            "top_new_in_step2": only2[:5],
        }
    return out


def compare_bilateral(r_left, r_right):
    ml, mr = level_map(r_left), level_map(r_right)
    out = {}
    for k in sorted(set(ml) | set(mr)):
        sl, sr = set(ml.get(k, {})), set(mr.get(k, {}))
        both = sl & sr
        rep_recs = []
        for s in both:
            a, b = ml[k][s], mr[k][s]
            rep_recs.append({
                "motif": a["motif"],
                "left_kind": a["kind"],
                "right_kind": b["kind"],
                "left_obs": a["observed"],
                "left_exp": a["expected"],
                "right_obs": b["observed"],
                "right_exp": b["expected"],
                "left_res": a["residual"],
                "right_res": b["residual"],
                "left_pwm": a.get("pwm"),
                "right_pwm": b.get("pwm"),
            })
        rep_recs.sort(key=lambda x: -(x["left_res"] + x["right_res"]))
        n_sh_any = sum(1 for x in rep_recs if x["left_kind"] == "shoulder" or x["right_kind"] == "shoulder")
        n_sh_both = sum(1 for x in rep_recs if x["left_kind"] == "shoulder" and x["right_kind"] == "shoulder")
        out[k] = {
            "n_left": len(sl),
            "n_right": len(sr),
            "n_replicated": len(both),
            "pct_of_min": round(100.0 * len(both) / max(1, min(len(sl), len(sr))), 1) if (sl and sr) else 0.0,
            "n_replicated_shoulder_any": n_sh_any,
            "n_replicated_shoulder_both": n_sh_both,
            "replicated": rep_recs,
        }
    return out


def main():
    report = {"runs": {}}
    for p in sorted(OUT_DIR.glob("*.json")):
        if p.name in ("worm_results.json", "analysis_summary.json"):
            continue
        res = json.loads(p.read_text())
        if "levels" in res:
            report["runs"][res["name"]] = summarize_run(res)

    # Step 1 vs Step 2 comparisons
    report["step1_vs_step2"] = {}
    for base in ("worm_bio_ge3", "worm_bio_ge1", "fly_early_ge3", "fly_higher_ge5",
                 "fly_left_ge5", "fly_right_ge5", "fly_whole_ge5"):
        r1, r2 = load_if_exists(f"{base}_step1"), load_if_exists(f"{base}_step2")
        if r1 and r2:
            report["step1_vs_step2"][base] = compare_step1_vs_step2(r1, r2)

    # Bilateral Left vs Right comparisons
    report["bilateral"] = {}
    for step in (1, 2):
        rl, rr = load_if_exists(f"fly_left_ge5_step{step}"), load_if_exists(f"fly_right_ge5_step{step}")
        if rl and rr:
            report["bilateral"][f"fly_ge5_step{step}"] = compare_bilateral(rl, rr)

    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(report, indent=2))
    print("=== RUN SUMMARY ===")
    for name, s in report["runs"].items():
        print(f"  {name:26s} n={s['n']:4d} e={s['e']:5d} step={s['step']} max_k={s['max_k']:2d} "
              f"tot={s['total']:4d} (pk={s['peaks']:3d}, sh={s['shoulders']:3d}) {s['grow_sec']:6.1f}s  {s['by_k']}")
    if report["bilateral"]:
        print("\n=== BILATERAL LEFT vs RIGHT REPLICATION ===")
        for tag, bk in report["bilateral"].items():
            print(f"  [{tag}]")
            for k, v in bk.items():
                print(f"    k={k:2d}: L={v['n_left']:3d} R={v['n_right']:3d} L&R={v['n_replicated']:3d} "
                      f"({v['pct_of_min']:5.1f}%)  rep_shoulders(any={v['n_replicated_shoulder_any']}, both={v['n_replicated_shoulder_both']})")
    if report["step1_vs_step2"]:
        print("\n=== MAX_STEP=1 vs MAX_STEP=2 ===")
        for tag, sk in report["step1_vs_step2"].items():
            diffs = {k: (v["n_step1"], v["n_step2"], v["n_new_in_step2"]) for k, v in sk.items() if v["n_step1"] or v["n_step2"]}
            print(f"  {tag:20s}: k -> (s1, s2, new_in_s2) = {diffs}")


if __name__ == "__main__":
    main()
