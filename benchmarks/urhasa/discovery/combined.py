"""Report syntax-weighted coverage alongside distinct native truth tables."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys


def combine(root):
    categories = defaultdict(set)
    summary = defaultdict(lambda: defaultdict(int))
    for directory in ("results", "odd"):
        for f in sorted((root/directory).glob("*.json.gz")):
            for trial in json.loads(gzip.decompress(f.read_bytes())):
                for group in trial["panels"]:
                    for _, _, _, table, kind, safe, bad, arms in group["cases"]:
                        level = group["level"]
                        if level == "none":
                            identity = (trial["family"], tuple(table))
                            categories["all"].add(identity)
                            if safe:
                                categories["identified"].add(identity)
                                categories[kind].add(identity)
                                categories[trial["family"]].add(identity)
                        row = summary[level]
                        row["trees"] += 1
                        row["identified"] += safe
                        row["wrong_grounding"] += bool(bad)
                        for method, (status, errors, ops, checks, work, null) in arms.items():
                            row[method+"_correct"] += errors == 0
                            row[method+"_wrong"] += bool(errors)
                            row[method+"_work"] += work
                            row[method+"_fit512"] += errors == 0 and work <= 512
                            if method != "guess" and errors is not None:
                                assert safe and errors == 0 and null == len(table)
    return dict(distinct_without_anchors={k: len(v) for k, v in categories.items()},
                paired_counts=summary)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    print(json.dumps(combine(path), indent=2, sort_keys=True))
