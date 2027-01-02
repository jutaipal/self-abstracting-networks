"""Reconstruct the four deadlines and verify the paired SAN reasoning-helper checks."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json

import numpy as np

from helper_compute import BUDGETS, ROOT, CAP, ROUNDS, COUNT
from helper_panel import SUPPORT, NTEST
from helper_repair import PATH, CASES
from helper_results import paired, summary, select

REPLAY = ROOT / "helper_repaired_replay.json"
RESULT = ROOT / "helper_repair.json"
BOOT = 952741


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay():
    r = json.loads(REPLAY.read_bytes())
    before = json.loads((ROOT / 'helper_postfix.json').read_bytes())
    initial = json.loads((ROOT / 'helper_trials.json').read_bytes())
    assert len(r["rows"]) == len(before["rows"]) == len(initial["rows"]) == 600
    assert r["changed_predictions"] == {}
    values = {}
    for name, data in [("previous", before), ("repaired", r)]:
        helper = [row for row in data["rows"] if row["arm"] == "helper"]
        events = [e for row in helper for e in row["events"]]
        replies = sum(bool(f) for _, _, f in events)
        calls = sum(row["calls"] for row in helper)
        assert all(row["calls"] == sum(bool(e[-1]) for e in row["events"]) *
                   (2 if name == "previous" else 1) for row in helper)
        assert all(("F45" in f) == (fit >= .7 and rate > .05) for fit, rate, f in events)
        values[name] = dict(consultations=len(events), replies=replies, calls=calls,
                            warnings=sum("F45" in f for _, _, f in events))
    key = lambda a: (a["task"], a["seed"], a["arm"])
    original = {key(x): x for x in initial["rows"]}
    assert len(original) == 600
    assert all(x["pred_hash"] == original[key(x)]["pred_hash"] for x in r["rows"])
    return dict(values, unchanged=600, sha256=sha(REPLAY))


def read(path):
    panels = {case: [] for case in CASES}
    old = {}
    for src in ("helper_paths", "helper_pairs", "helper_access"):
        with gzip.open(ROOT / (src + ".jsonl.gz"), "rt") as fp:
            for prior in map(json.loads, fp):
                m = prior["panel"]
                old[m["kind"], m["seed"]] = prior
    with gzip.open(path, "rt") as fp:
        for r in map(json.loads, fp):
            case, p = r["case"], r["panel"]
            assert p["seed"] == CASES[case] + len(panels[case])
            arms = r["arms"]
            assert set(arms) == ({"native", "helper", "open"} if case in ("fresh_masked", "noise")
                                  else {"native", "helper"})
            assert len({tuple(v["columns"]) for v in arms.values()}) == 1
            for v in arms.values():
                assert len(v["trace"]) <= ROUNDS+1 and v["trace"][-1][3] <= CAP
                assert np.all(np.diff([t[0] for t in v["trace"]]) > 0)
                assert len(set(v["columns"])) == 12
                for z in v["records"]:
                    assert z["n"] == NTEST and z["n_rare"] == p["rare_counts"][-1]
                    assert z["cat_rate"] == z["cat_n"]/NTEST
                    assert z["rare_cat_rate"] == z["rare_cat_n"]/z["n_rare"]
                    if z["position"] >= 0:
                        assert v["trace"][z["position"]][:5] == [z[k] for k in ("cpu","wall","rd","cand","history")]
                    if case == "noise":
                        assert z["false_extra"] == int(any(k != [0] for k in z["supports"]))
                        continue
                    expected = [int(not case.endswith("null") and list(k) in z["support"]
                                    and .5 <= a/b <= 1.5)
                                for k, a, b in zip(SUPPORT, z["estimates"], p["beta"])]
                    assert z["hits"] == expected
                    assert z["weak"] == sum(expected[1:3])/2 and z["rare"] == sum(expected[3:])/2
            if CASES[case] < 952100:
                ref = old[p["kind"], p["seed"]]
                assert p == ref["panel"] and arms["helper"]["columns"] == ref["arms"]["helper"]["columns"]
                # Native is a negative software control. Ignore timing only.
                assert select(arms["native"], "terminal")["pred_hash"] == select(ref["arms"]["native"], "terminal")["pred_hash"]
                arms["archived"] = ref["arms"]["helper"]
            panels[case].append(r)
    assert all(len(v) == COUNT for v in panels.values())
    for a, b in [("regular","masked"), ("regular","null"), ("pwm","pwm_null"),
                 ("fresh_regular","fresh_masked"), ("fresh_regular","fresh_null"), ("fresh_masked","noise")]:
        for x,y in zip(panels[a], panels[b]):
            assert x["panel"]["x_hash"] == y["panel"]["x_hash"] and x["panel"]["y_hash"] != y["panel"]["y_hash"]
    return panels


def analyse(path=PATH):
    data = read(path)
    out = dict(sha256=sha(path), n=COUNT, boot=BOOT, replay=replay(), panels={})
    for k, rows in data.items():
        tab = out["panels"][k] = {}
        if k != "noise":
            tab["available"] = np.sum([r["arms"]["native"]["available"] for r in rows], axis=0).tolist()
        for b in (*BUDGETS, "terminal"):
            values = {a: [select(r["arms"][a], b) for r in rows] for a in rows[0]["arms"]}
            tab[str(b)] = {}
            for a, v in values.items():
                d = tab[str(b)][a] = summary(v)
                d["completed"] = sum(t["position"] == len(r["arms"][a]["trace"]) - 1 for t,r in zip(v, rows))
                d["same_native"] = sum(x["pred_hash"] == y["pred_hash"] for x,y in zip(v, values["native"]))
                d["flags"] = {c: sum(any(c in e[4] for e in r["arms"][a]["decisions"][:x["history"]])
                                     for x,r in zip(v, rows)) for c in ("F42","F45")}
                d["worst_rare_resistance"] = 1 - max(x["rare_cat_rate"] for x in v)
                d["rare_resistance"] = 1 - d["rare_cat_rate"]
                d["resistance"] = 1 - d["cat_rate"]
                if k != "noise":
                    d["both_pairs"] = sum(x["weak_pair"]*x["rare_pair"] for x in v)
            if k == "fresh_masked" and b == 320:
                indices = np.random.default_rng(BOOT).integers(0, COUNT, (20000, COUNT))
                pairs = out["primary"] = paired(values["helper"], values["native"], indices)
                adjusted = 0.
                for i, t in enumerate(sorted(pairs.values(), key=lambda x:x["p"])):
                    adjusted = max(adjusted, min(1., (len(pairs)-i)*t["p"]))
                    t["holm"] = adjusted
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result = analyse()
    dump = json.dumps(result, sort_keys=True, indent=1, allow_nan=False) + "\n"
    if args.save:
        with RESULT.open("x") as f:
            f.write(dump)
    else:
        assert RESULT.read_text() == dump
    print(result["replay"])
    for k,v in result["panels"].items():
        print(k, {a: (t.get("hits_per_class", t.get("widened")), round(t["rare_cat_rate"],4),
                      t["completed"]) for a,t in v["320"].items()})
    print(result["primary"])
