"""Aggregate paired compiler outcomes. Counts are descriptive and share algebras."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys


def aggregate(root):
    stats = defaultdict(lambda: defaultdict(int))
    resources = json.loads((root/"resources.json").read_text())
    timing = {k: round(sum(v[k] for v in resources["times"].values()), 5)
              for k in next(iter(resources["times"].values()))}
    cores = set()
    for f in sorted(root.glob("*.json.gz")):
        for data in json.loads(gzip.decompress(f.read_bytes())):
            family, seed = data["family"], data["seed"]
            for panel in data["panels"]:
                level = panel["level"]
                for k, core in panel["core"].items():
                    cores.add((family, level, int(k), core["all"], core["common"], panel["maps"]))
                for depth, expr, size, table, kind, safe, bad, outputs in panel["cases"]:
                    strata = ["all", family, kind, f"depth{depth}", panel["direction"],
                              str(seed), f"{family}_{kind}"]
                    if kind not in ("projection", "constant"):
                        strata.append("nontrivial")
                    for arm, (status, errors, ops, checks, cells, null) in outputs.items():
                        for group in strata:
                            x = stats[level, group, arm]
                            x["n"] += 1
                            x["safe"] += safe
                            x["emitted"] += errors is not None
                            x["correct"] += errors == 0
                            x["wrong"] += bool(errors)
                            x["unidentified_emissions"] += errors is not None and not safe
                            x["wrong_rows"] += errors or 0
                            x["rows_emitted"] += len(table) if errors is not None else 0
                            x["ambiguous"] += status == "ambiguous"
                            x["limited"] += status == "budget"
                            x["unresolved"] += status == "unresolved"
                            x["checks"] += checks
                            x["cells"] += cells
                            x["output_ops"] += ops or 0
                            x["null_pass"] += null == 0
                            x["false_grounding_wrong"] += bool(bad)
    with (root/"summary.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["level", "group", "arm", *next(iter(stats.values()))])
        for key, row in sorted(stats.items()):
            writer.writerow([*key, *row.values()])
    print(timing)
    for key, row in sorted(stats.items()):
        if key[1] == "all" or (key[0] == "none" and key[2] == "whole_all"):
            print(*key, *(row[k] for k in ("n", "safe", "correct", "wrong", "checks", "cells")))
    print("core counts", sorted(cores))
    return stats


if __name__ == "__main__":
    aggregate(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("results"))
