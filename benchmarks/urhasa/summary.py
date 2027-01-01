"""Descriptive counts across overlapping tasks. Never pool these as IID evidence."""
import json
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).with_name("results")


def main():
    data = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("n*_73*.json"))]
    resources = json.loads((RESULTS / "resources.json").read_text())
    for arm in data[0]["arms"]:
        results = [case["arms"][arm] for case in data]
        print(arm)
        for group in results[0]["groups"]:
            cells = [r["groups"][group] for r in results]
            print(group, {k: sum(x[k] for x in cells) for k in cells[0]})
        print("median native ops", median(row[3] for r in results for row in r["rows"]))
        print("attempts", sum(r["trace"][0]["attempts"] for r in results),
              "seconds", round(sum(t[arm] for t in resources["seconds_by_search"].values()), 4))
    four = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("four_*.json"))]
    for cap in ("3", "12"):
        counts = [d["results"][cap]["counts"] for d in four]
        print("four inputs", cap, counts, "medians", list(map(median, zip(*counts))))
    guarded = json.loads((RESULTS / "reserve.json").read_text())
    for cap in (3, 12):
        print("reserved", cap, [(d["floor"], d["unguarded"], len(d["ids"]))
                               for d in guarded if d["cap"] == cap])
    graphs = json.loads((RESULTS / "graphs.json").read_text())
    print("graph bit medians", [median(x["passes"][0][i] for x in graphs["rows"]) for i in range(3)])
    print("graph identical codes", sum(p[3] for r in graphs["rows"] for p in r["passes"]))
    finite = json.loads((RESULTS / "finite.json").read_text())
    for domain in ("binary", "ternary"):
        print(domain, [(x["cases"], x["writer"]["trace"]) for x in finite[domain]])
    for case in data:
        print(case["target"], case["seed"], "chosen", case["stage"],
              "train", len(case["train"]), "validation", len(case["validation"]),
              "test", len(case["test"]), "defs", case["discovery"]["definitions"])


if __name__ == "__main__":
    main()
