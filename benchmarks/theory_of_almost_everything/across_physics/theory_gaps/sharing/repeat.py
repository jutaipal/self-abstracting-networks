"""Analyze the archived independent execution of each identical schedule."""
from pathlib import Path
import csv
import json
import numpy as np
import score
from scale import FRESH
from design import SEEDS


def rows(path):
    with path.open() as f:
        return [{k:v for k,v in row.items() if k!="ns"} for row in csv.DictReader(f)]


def main():
    assert __debug__
    c=np.array(json.loads((score.OUT/"design.json").read_text())["crossed"]["answer"]["c"])
    result={}
    score.OUT=score.OUT/"repeat"
    score.OUT.mkdir(exist_ok=True)
    for seed in SEEDS+FRESH:
        host=score.HERE
        assert rows(host/f"observed/{seed}.csv")==rows(host/f"replayed/{seed}.csv")
        result[seed]=score.score(seed,host/"replayed",c)
    score.dump("summary.json",result)
    print("Matched schedules, operation counts and checksums for all four archived timing repeats.")


if __name__=="__main__":
    main()
