"""Paired offline resource accounting on the full execution traces."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import sys


def compare(root):
    out = defaultdict(lambda: [0, 0, 0, 0])
    for path in sorted(root.glob("*.json.gz")):
        for panel in json.loads(gzip.decompress(path.read_bytes())):
            for group in panel["panels"]:
                for case in group["cases"]:
                    a, b = (case[-1][order+"_all"] for order in ("whole", "bottom"))
                    assert (a[1] == 0) == (b[1] == 0)
                    for limit in (32, 64, 128, 256, 512, 1024, 2048, None):
                        for kind in ["all", case[4]]:
                            record = out[group["level"], kind, limit]
                            found = [x[1] == 0 and (limit is None or x[4] <= limit)
                                     for x in (a, b)]
                            record[0] += 1
                            record[1] += found[0]
                            record[2] += found[1]
                            record[3] += found[1] and not found[0]
    with (root/"work.tsv").open("w") as f:
        print("level", "kind", "cells", "n", "whole", "bottom", "bottom_only", sep="\t", file=f)
        for (level, kind, limit), record in out.items():
            print(level, kind, limit or "inf", *record, sep="\t", file=f)


if __name__ == "__main__":
    compare(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("results"))
