"""Deterministic interoperability and source checks. Run from the repo root with PYTHONPATH=."""
import argparse
import hashlib
from fractions import Fraction
from statistics import mean
import re
import csv
from copy import deepcopy
import itertools
import json
from pathlib import Path

from attribution import HERE, Ledger, digest, languages, evaluate_set, require
from san.hasa.urhasa.terms import Language, Op
from san.hasa.urhasa.writer import UrHASA


def must_reject(fn):
    try:
        fn()
    except ValueError:
        return True
    raise RuntimeError("invalid provenance accepted")


def audit():
    ledger = Ledger()
    graph, roots = ledger.hasa()
    groups, traces = {}, {}
    for group, root in roots.items():
        expected = ledger.compose(group)
        ids, code, n = ledger.decompose(graph, root)
        require(ids == expected, f"incorrect marker support for {group}")
        groups[group] = ids
        bp = ledger.sc(ids)
        require(not bp.has_formal_guarantee, "expected heuristic semantic composition")
        plan = json.loads(json.dumps(bp.to_dict()))
        require(ledger.restore(plan, expected) == ledger.packet(expected), "SC trace")
        for tamper in ("swap", "omit", "source"):
            bad = deepcopy(plan)
            if tamper == "swap":
                bad["credits"][0], bad["credits"][1] = bad["credits"][1], bad["credits"][0]
            if tamper == "omit":
                bad["injected"].pop()
            if tamper == "source":
                bad["credits"][0] += "!"
            must_reject(lambda: ledger.restore(bad, expected))
        traces[group] = dict(ids=sorted(ids), code=code, max_paths=n,
                             packet_sha256=digest(ledger.packet(expected)))
    union = ledger.compose(*ledger.outputs)
    full, _, _ = ledger.decompose(graph, graph.root_id)
    require(full == union == set(ledger.rows), "incomplete union")
    require(ledger.restore(ledger.sc(union).to_dict(), union) == ledger.packet(union), "joint plan")
    pairs = []
    for a, b in itertools.combinations(groups, 2):
        requested = groups[a] | groups[b]
        plan = json.loads(json.dumps(ledger.sc(requested).to_dict()))
        reduced = ledger.from_plan(plan, a, b)
        sub, branches = reduced.hasa()
        parts = {k: reduced.decompose(sub, r)[0] for k, r in branches.items()}
        for k in (a, b):
            require(parts[k] == groups[k], "cross-output contamination")
        rebuilt = reduced.sc(parts[a] | parts[b]).to_dict()
        require(rebuilt == plan, "SC to H-ASA to SC mismatch")
        pairs.append([a, b, len(requested), len(parts[a] & parts[b])])
    # Independent projection test. Swap the logged proposer and implementer on each of these
    # connected pairs, holding claims and graph fixed. Both actors still exist in the data.
    swaps = []
    for a, b in [("hierarchy", "orchestrator"), ("ur_request", "writer"),
                 ("trap_request", "trap_design"), ("inference_request", "inference_engine"),
                 ("mdl", "prototype"), ("path_early", "sign_trap"),
                 ("review", "director_theory"), ("layer_request", "layer_code")]:
        altered = Ledger(deepcopy(ledger.data))
        x, y = altered.rows[a], altered.rows[b]
        for field in ("actor", "basis"):
            x[field], y[field] = y[field], x[field]
        ids = {a, b}
        plan = ledger.sc(ids).to_dict()
        changed = altered.sc(ids).to_dict()
        require(plan["target_vector_7d"] == changed["target_vector_7d"], "style changed")
        require(plan["credits"] != changed["credits"], "lost actor")
        must_reject(lambda: ledger.restore(changed, ids))
        # A structurally self-consistent false history still closes its own loop.
        require(altered.restore(changed, ids) == altered.packet(ids), "internal round trip")
        swaps.append(dict(pair=[a,b], same_style=True, self_consistent=True, rejected_by_pin=True))
    for defect in ("cycle", "duplicate", "dangling", "no_source"):
        damaged = deepcopy(ledger.data)
        row = damaged["records"][0]
        if defect == "cycle":
            row["links"] = [{"kind": "related", "to": row["id"]}]
        if defect == "duplicate":
            damaged["records"].append(row)
        if defect == "dangling":
            row["links"] = [{"kind": "related", "to": "missing"}]
        if defect == "no_source":
            row["evidence"] = []
        must_reject(lambda: Ledger(damaged))

    L, R, bridge = languages()
    # Neither nested query was used for primitive compilation. Check each translation
    # against ordinary set arithmetic, including the intermediate representation.
    expr = ("peel", ("union", 0, 1), ("intersect", 1, 2))
    other = ("xor", ("mul", 0, 1), 2)
    checks = {}
    for label, t, f, g, target, source, oracle in [
        ("sets", expr, bridge.forward, bridge.backward, R, L, lambda a,b,c: (a|b)-(b&c)),
        ("ring", other, bridge.backward, bridge.forward, L, R, lambda a,b,c: (a&b)^c)]:
        out = f.write(t)
        back = g.write(out)
        cases = list(itertools.product((0,1), repeat=3))
        for bits in cases:
            expected = oracle(*bits)
            require(source.evaluate(t,*bits) == target.evaluate(out,*bits)
                    == source.evaluate(back,*bits) == expected, "truth-table mismatch")
        # Pack the same pointwise functions into Python integer bit sets for all triples.
        keys = list(ledger.rows)
        def pack(ids):
            return sum(1 << j for j, i in enumerate(keys) if i in ids)
        def execute(term, args):
            if isinstance(term, int):
                return args[term]
            op, a, b = term
            x, y = execute(a, args), execute(b, args)
            return {"xor": x^y, "mul": x&y, "union": x|y, "intersect": x&y,
                    "peel": x & ~y}[op]
        n = 0
        for args in itertools.product(groups.values(), repeat=3):
            truth = pack(oracle(*args))
            binary = tuple(map(pack,args))
            require(execute(out,binary) == execute(back,binary) == truth, "nested mismatch")
            n += 1
        checks[label] = dict(triples=n, boolean_rows=len(cases), term=t, translation=out,
                             reverse=back, rules=f.rules)
    only = Language.finite("merge only", (0,1), (Op("or", 2, max),))
    ablation = UrHASA.fit(L, only, max_ops=4, budget=800, rounds=2)
    missing = sorted(ablation.forward.missing)
    require(missing == ["intersect","peel"], "merge-only control")
    # Example of removing only one output's unique contribution while protecting shared context.
    a, b = groups["translation"], groups["composition"]
    term = ("peel", ("union", 0, 1), ("peel", 1, 0))
    keep = evaluate_set(R, bridge.forward.write(term), ledger.rows, (a, b))
    require(keep == a and a & b and b-a, "shared parent protection")
    unknown = sorted(ledger.restrict(union, actor="unknown"))
    require(unknown == ["asa_loop"], "review any changed gaps")
    for key, basis in (("prototype", "artifact_match"), ("snapshot", "artifact_match"),
                       ("sign_trap", "conversation_match"), ("global_certificate", "conversation_match"),
                       ("review", "document_match")):
        row = ledger.rows[key]
        refs = {e["ref"] for e in row["evidence"]}
        require(row["actor"] == "ChatGPT" and row["basis"] == basis and
                "receipts" in refs and len(refs) > 1, "lost recovery evidence for " + key)
    require({"sign_trap", "global_certificate", "escape_control"} <= groups["testing"]
            and ledger.rows["trap_design"]["actor"] == "Claude", "lost separate traps")
    require(ledger.rows["sc_origin"]["actor"] == "JT" and ledger.rows["sc"]["actor"] == "Gemini"
            and ledger.rows["api_advice"]["actor"] == "API", "lost music provenance")
    return dict(ledger_sha256=digest(ledger.data), records=len(union),
                references=len(ledger.sources), groups=traces, actors_unresolved=unknown,
                record_occurrences=sum(map(len, groups.values())), membership=checks,
                pairs_name_name_union_overlap=pairs,
                translation_control_missing=missing, altered_histories=swaps,
                malformed_plans_rejected=3*len(groups), malformed_ledgers_rejected=4,
                shared_example=dict(shared=sorted(a&b), composition_only=sorted(b-a),
                                    removed_if_naive=sorted(a&b), restored=sorted(keep)))


def recovery_checks(ledger, raw):
    """Check public evidence. Private session identity cannot be reconstructed from Git."""
    for key, body in raw.items():
        data = body.encode()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        require(blob == ledger.sources[key]["blob"], "changed evidence file " + key)
    manifest = {path: h for h, path in (line.split("  ", 1)
                                        for line in raw["manifest"].splitlines())}
    early = ("ddc98fdc", "dream", "bool", "continuous", "discrete", "localruns", "gateruns",
             "hasse", "weighted", "wake", "wake2", "rewrite", "algruns")
    for key in early:
        path = ledger.sources[key]["path"]
        require(hashlib.sha256(raw[key].encode()).hexdigest() == manifest[path], "snapshot " + key)
    for key, copy in ledger.data["revision"]["priority_copies"].items():
        require(copy["blob"] == ledger.sources[key]["blob"], "inconsistent archive pins")
    bodies, sizes = [], []
    for i in range(1, 5):
        blocks = re.split(r"^## Thread [^\n]+ \((\d+) prompts\)$", raw[f"priority{i}"], flags=re.M)
        for n, block in zip(blocks[1::2], blocks[2::2]):
            entries = re.findall(r"^### Prompt (\d+)\n~~~text\n([\s\S]*?)\n~~~\s*$", block, re.M)
            require([int(j) for j, _ in entries] == list(range(1, int(n)+1)), "archive numbering")
            sizes.append(int(n))
            bodies.extend(t for _, t in entries)
    truncations = [int(n) for t in bodies for n in re.findall(r"<truncated (\d+) bytes>", t)]
    require((len(sizes), len(bodies), len(set(bodies))) == (17, 527, 480)
            and truncations == [596, 3616, 6211], "archive coverage")

    def tsv(key):
        return list(csv.DictReader(raw[key].splitlines(), delimiter="\t"))

    gates = tsv("gateruns")
    require(len(gates) == 3 and all(int(r["new_edges"]) == 0 for r in gates), "gate control")
    local = {(r["mode"], int(r["seed"])): r for r in tsv("localruns")}
    edges = {m: mean(int(local[m, i]["edges"]) for i in range(3)) for m in ("plastic", "prune")}
    require(edges == {"plastic": 24, "prune": 54} and
            float(local["plastic", 2]["RMSE"]) > float(local["prune", 2]["RMSE"]), "local edits")
    alg = [r for r in tsv("algruns") if r["method"] == "adaptive_rewrite"]
    require(len(alg) == len({(r["kind"], r["noise"], r["seed"]) for r in alg}) == 80, "rewrite cells")
    mixed = [mean(float(r["rmse"]) for r in alg if r["kind"] == "mixed" and float(r["noise"]) == n)
             for n in (0.25, 1.0)]
    require([round(x, 3) for x in mixed] == [0.185, 0.868], "mixed results")
    losses = {tuple(r["ix"]): r["mse"] for r in json.loads(raw["proxydata"])}
    require(losses[0, 1] == 0 < losses[2, 3] < min(losses[i, j] for i in (0, 1)
            for j in (2, 3)), "proxy swap comparison")
    control = json.loads(raw["equal"], parse_float=Fraction)
    config = control["config"]
    gap = config["trap"] - config["optimum"]
    require(gap == Fraction(61, 80) and config["seed"] == 27831, "reachability values")
    paired = tsv("equaltsv")
    require([int(r["i"]) for r in paired] == list(range(100)), "unpaired trials")
    counts = {}
    for col, label in zip(list(paired[0])[1:], ["trapLocal", "trapContinued", "trapRewrite"]):
        counts[label] = sum(abs(float(r[col]) - config["optimum"]) <= 1e-7 for r in paired)
        require(counts[label] == control["summary"][label]["global"], "wrong endpoint count")
    counts["random"] = json.loads(raw["reachdata"])["summary"]["random"]["global"]
    require(list(counts.values()) == [0, 0, 100, 81], "initialisation control")
    return dict(snapshot_files_checked=len(early), prompts_by_thread=sizes,
                prompt_entries=len(bodies), distinct_texts=len(set(bodies)),
                marked_missing_bytes=truncations, mean_edges=edges, mixed_rmse=mixed,
                proxy_pair_mse=losses[2, 3], gap=str(gap), global_counts=counts, seed=config["seed"])


def historical(cache):
    ledger = Ledger()
    raw, n = ledger.check_sources(cache)
    prices = [dict(seed=r["seed"], **{k:r["between"][k]
              for k in ("calls", "mixed", "translate_power")}) for r in json.loads(raw["prices"])]
    size = sum(r["calls"] for r in prices)
    require(size == 3072 and len(set(r["seed"] for r in prices)) == len(prices) == 6, "banks")
    means = {key: sum(r[key] for r in prices)/size for key in ("mixed","translate_power")}
    require([round(means[k], 2) for k in ("mixed","translate_power")] == [44.06,47.87], "prices")
    trap = list(csv.DictReader(raw["raw"].splitlines(), delimiter="\t"))
    mse = {r["method"]: float(r["test_excess"]) for r in trap}
    require(all(r["seed"]=="71001" and r["n_train"]=="48000" for r in trap), "trap inputs")
    require(mse["mini_ag"] < mse["conditional"] < mse["recursive64"], "rank")
    header = lambda ref: raw[ref].split("\n")[2]
    require(header("69700662") == header("8e5597e2") != header("b44fb82d"), "header comparison")
    prompts = re.findall(r"^### Prompt (\d+)\n~~~text\n([\s\S]*?)\n~~~\s*$",raw["music"],re.M)
    require([int(k) for k,_ in prompts] == list(range(1,409)), "non-consecutive archive")
    require(ledger.data["revision"]["archive_copy"]["blob"] == ledger.sources["music"]["blob"],
            "the two copies were expected to be identical")
    counts = {}
    noise = list(csv.DictReader(raw["craw"].splitlines()))
    for dim in [(64,5),(220,40)]:
        rows = [r for r in noise if (int(r["n"]),int(r["d"])) == dim and float(r["shift"]) == 0]
        pairs = {(int(r["seed"]),int(r["labels"])):int(r["vis_rank"]) for r in rows}
        require(len(rows) == len(pairs) == 200 and set(pairs) == set(itertools.product(
                range(100), (0,1))), "incomplete seed pairs")
        counts["%dx%d"%dim] = [sum(pairs[i,l] > 0 for i in range(100)) for l in (0,1)]
    require(counts == {"64x5":[1,100], "220x40":[0,100]}, "recount mismatch")
    return dict(music_prompts=len(prompts), distinct_texts=len(set(t for _,t in prompts)),
                positive_rank_untagged_then_labelled=counts,
                distinct_source_ranges=n, source_files=len(raw), prices=prices,
                mean_bits=means, per_bank_saving=(means["translate_power"]-means["mixed"])*512,
                staircase=trap, recovery=recovery_checks(ledger, raw))


def index():
    ledger = Ledger()
    lines = ["# SAN contribution index", "",
             "Each link points to a fixed file revision. The labels describe documented acts. "
             "The same person or system can contribute at several stages.", "",
             "[Interpretation and tests](README.md) · [Session evidence](RECOVERY.md) · [Gaps](GAPS.md) · [Machine-readable records](attribution.json)", "",
             "| Record | Actor and role | Contribution | Evidence |", "|---|---|---|---|"]
    for key, row in ledger.rows.items():
        refs = []
        for e in row["evidence"]:
            s = ledger.sources[e["ref"]]
            refs.append(f"[{len(refs)+1}]({s['url']}#L{e['first']}-L{e['last']})")
        if "external_source" in row:
            refs.append(f"[upstream]({row['external_source']['url']})")
        desc = (row["claim"] + " " + row.get("note","")).strip()
        actor = ledger.data["actors"][row["actor"]]
        role = row["role"].replace("_"," ")
        if row["basis"].endswith("_match"):
            role += " · " + row["basis"].replace("_", " ")
        lines.append(f"| {key} | {actor} · {role} | {desc} | {' '.join(refs)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, help="raw sources already fetched from pinned commits")
    p.add_argument("--git", action="store_true", help="check evidence via local Git object database")
    p.add_argument("--write", action="store_true", help="regenerate files after source verification")
    args = p.parse_args()
    results = audit()
    if args.git or args.cache:
        results["historical"] = historical(args.cache)
    file = HERE / "results.json"
    if args.write:
        require("historical" in results, "regeneration requires --git or --cache")
        file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        (HERE/"INDEX.md").write_text(index())
    else:
        prior = json.loads(file.read_text())
        if "historical" not in results:
            del prior["historical"]
        require(json.loads(json.dumps(results)) == prior, "changed results")
        require((HERE/"INDEX.md").read_text() == index(), "index differs")
    print("Verified", results["records"], "records and", len(results["groups"]), "outputs.")
    print("Evidence checked" if "historical" in results else "Local replay only. Use --git to check evidence.")
