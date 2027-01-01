"""Reversible decomposition of the frozen SAN attribution set. No model calls or training."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import subprocess

from attribution import HERE, Ledger, digest, evaluate_set, languages, require

BASE = "2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f"
FROZEN = "e278b3c7024e48da65b3bb9ac6c8f143227fa19810c7873bb8aff1e8ee34c4a7"
FIRST = dict(commit="b358e56da08e01adafea6d2d6c19819e34b8096a",
             blob="5152a8dac5ee835da2af06c2130db12defe7f716", path="README.md")
# Hand-coded correspondence, frozen before the calculation. The unit is the
# scientific content of a whole ledger entry. No priority inference from a match.
EDIT = {"rewire", "draft", "edits"}
FULL = EDIT | {"sc_objective", "prior"}
VERSIONS = [
    ("snapshot", "ddc98fdc", 3, set(), "simpler reusable computational representations"),
    ("first_personal", "b358e56d", 2, set(), "learn the features either during training or later"),
    ("revised", "b7fe9995", 3, EDIT, "discrete reversible edits"),
    ("two_paragraph", "b44fb82d", 5, FULL, "effectively combine prior knowledge"),
    ("current", "8e5597e2", 5, FULL | {"scope_edit"}, "Data quality, model capacity and the search procedure")]
# Documented examples only. Do not turn a missing timestamp into a later event.
EARLY = {
    "2 Dec": "dream mdl prototype",
    "3–9 Dec": "hasse_graph wake_sleep",
    "12 Dec": "algebra_request algebra_rewrite",
    "16 Dec": "proxy_request proxy_trap path_early",
    "17 Dec": "sign_trap anchor_path benchmark_request critique adoption",
    "18 Dec before 09:44 UTC": "global_certificate trap_design trap_request"}
EXCLUDE = {"programme", "preamble", "guide", "claude_review"}
WEAK = {"related", "parallels", "context", "interprets", "compares", "contrasts", "summarises"}
RETRO = {"means_for", "generalises", "motivated_by", "documents", "interprets", "context"}


def sourcecheck(ledger, cache):
    data, n = ledger.check_sources(cache)
    if cache is None:
        data["b358e56d"] = subprocess.check_output(["git", "show", FIRST["commit"]+":README.md"]).decode()
    else:
        data["b358e56d"] = (cache/"b358e56d").read_bytes().decode()
    refs = {**ledger.sources, "b358e56d": FIRST}
    for name, content in data.items():
        b = content.encode()
        require(hashlib.sha1(b"blob %d\0" % len(b)+b).hexdigest() == refs[name]["blob"], name)
    for ver, name, lines, _, phrase in VERSIONS:
        require(phrase in "\n".join(data[name].splitlines()[:lines]), ver)
    require(data["b7fe9995"].splitlines()[2].split(" My contribution")[0]
            == data["b44fb82d"].splitlines()[2], "18/20 changed wording")
    return len(data), n


def closure(ledger, group, omit=frozenset(), skip=frozenset()):
    pending, seen = list(ledger.outputs[group]), set()
    while pending:
        i = pending.pop()
        if i in seen or i in skip:
            continue
        seen.add(i)
        pending.extend(x["to"] for x in ledger.rows[i]["links"] if x["kind"] not in omit)
    return frozenset(seen)


def count_by(ledger, ids, key):
    return dict(sorted(Counter(ledger.rows[i][key] for i in ids).items()))


def exact_example():
    """An explicit alternative to a critic. Exact integer arithmetic on the Boolean cube."""
    cube = list(product((0, 1), repeat=3))
    observations = [(1, 1, 0), (0, 0, 1)]
    # r is a measured feature. Fit a shared coefficient and a coefficient for r.
    answers = [4, 3]
    k, h = answers[0]//2, answers[1]
    def f(d, x):
        u, v, r = x
        return k*(u+v)+h*r+d*(u-v)
    candidates = [-1, 0, 1]
    require(all([f(d,x) for x in observations] == answers for d in candidates), "matched training")
    test = [x for x in cube if x not in observations]
    followup = (1,0,0)
    require(len({f(d, followup) for d in candidates}) == len(candidates), "discrimination")
    cases = []
    for d in candidates:
        a,b = k+d, k-d
        restored = (a+b)//2, (a-b)//2
        require(restored == (k,d), "reversible split")
        require(all(f(d,x)==a*x[0]+b*x[1]+h*x[2] for x in cube), "representation")
        found = f(d,followup)-k
        remaining = [x for x in test if x!=followup]
        require(all(f(found,x)==f(d,x) for x in remaining), "corrected predictor")
        cases.append(dict(d=d, learned_weights=[a,b,h], response=f(d,followup),
                          errors_before=sum(f(0,x)!=f(d,x) for x in test),
                          errors_after=sum(f(found,x)!=f(d,x) for x in remaining)))
    return dict(observations=observations, values=answers, new_input=followup,
                n_before=len(test), n_after=len(remaining), cases=cases)


def analyse():
    """Use the previously published H-ASA group memberships as a fixed input.
    All membership rows for the research groups are evaluated as Boolean tables.
    The separate strict SC schema test is reported with its original outcome.
    """
    ledger = Ledger()
    previous = json.loads((HERE/"results.json").read_text())
    require(digest(ledger.data) == previous["ledger_sha256"] == FROZEN, "input version")
    rows = ledger.rows
    views = {k:frozenset(v["ids"]) for k,v in previous["groups"].items()}
    require(set(views)==set(ledger.outputs) and all(ledger.compose(k)==v for k,v in views.items()),
            "published H-ASA memberships disagree with ledger")
    with (HERE/"choices.tsv").open() as f:
        choices = list(csv.DictReader(f, delimiter="\t"))
    names = [r["group"] for r in choices]
    require(len(set(names)) == len(names) and set(names)==set(views)-EXCLUDE, "scope")
    for c in choices:
        ids = c["evidence"].split()
        require(set(ids) <= views[c["group"]] and bool(c["alternative"]), c["group"])
        require(rows[ids[0]]["preamble"]=="additional", "no nonheader witness")

    # Keep the strict schema comparison as a distinct outcome. No changes to SC.
    universe = frozenset(rows)
    plan = json.loads(json.dumps(ledger.sc(universe).to_dict()))
    projected = ledger.from_plan(plan, *views)
    schema = dict(full_registry_identical=digest(projected.data)==FROZEN,
                  omitted_keys={k:sorted(set(v)-set(projected.data[k]))
                                for k,v in ledger.data.items() if isinstance(v,dict) and v!=projected.data[k]},
                  n_matching_records=sum(projected.rows.get(i)==v for i,v in rows.items()),
                  output_roots_match=projected.outputs==ledger.outputs)
    # Two different contracts: lossless active records, and restoration of the
    # entire source schema when its original actor vocabulary is available.
    require(projected.packet(universe)==ledger.packet(universe) and
            list(projected.rows)==list(ledger.rows) and schema["output_roots_match"],
            "active record or output mismatch")
    require(all(projected.credit(i)==ledger.credit(i) for i in universe),
            "active credit mismatch")
    require(digest(ledger.data)==FROZEN, "source ledger was mutated")
    used = {r["actor"] for r in ledger.rows.values()}
    vocabulary = ledger.data["actors"]
    unused = {k:v for k,v in vocabulary.items() if k not in used}
    require(set(projected.data["actors"])==used, "unexpected active vocabulary")
    restored = {**projected.data, "actors":{**projected.data["actors"], **unused}}
    require(digest(restored)==FROZEN, "failed to restore source vocabulary")
    schema.update(active_records_and_credits_match=True, active_credit_count=len(universe),
                  original_registry_sha256=digest(ledger.data),
                  restored_with_unassigned_labels_sha256=digest(restored),
                  source_vocabulary_supplement=unused)
    from copy import deepcopy
    forged = deepcopy(ledger.data)
    by_id = {r["id"]:r for r in forged["records"]}
    proposal,build = by_id["asa_request"],by_id["asa_loop"]
    proposal["actor"],build["actor"] = build["actor"],proposal["actor"]
    fake = Ledger(forged).sc(universe).to_dict()
    require(fake["target_vector_7d"]==plan["target_vector_7d"] and fake["credits"]!=plan["credits"],
            "actor test")
    try:
        ledger.restore(fake,universe)
    except ValueError as exc:
        require(str(exc)=="credit or evidence mismatch", "unexpected rejection")
    else:
        raise ValueError("swapped ASA attributions accepted")
    schema["swapped_ASA_actors_rejected"] = True
    # Independently ask SC to compose the published research and control views.
    snapshots = {}
    memberships = {}
    for key, supplied in views.items():
        p = json.loads(json.dumps(ledger.sc(supplied).to_dict()))
        records = ledger.restore(p,supplied)["records"]
        memberships[key] = frozenset(x["id"] for x in records)
        snapshots[key] = digest(p)
    for key in views:
        require(memberships[key] == views[key], "changed public memberships")
    left,right,ur = languages()
    # A composition over all groups plus disjoint questions about provenance,
    # deliberately held out from truth-table synthesis.
    expr = ("peel", ("intersect", 0, 1), 2)
    forward = ur.forward.write(expr)
    reverse = ur.backward.write(forward)
    merge = ur.forward.write(("union",0,1))
    n_checks = 0

    def query(group, population, known):
        nonlocal n_checks
        values = group,population,known
        ids = evaluate_set(right, forward, universe, values)
        restored = evaluate_set(left, reverse, universe, values)
        kept = group & population & known
        both = evaluate_set(right,merge,universe,(kept,ids))
        require(ids == restored == (group & population)-known and
                both == (group & population) and not ids & kept,"different partitions")
        n_checks += 1
        return ids

    stated,extra,docs,results = [ledger.restrict(universe,preamble=t) for t in
                                  ("stated","additional","record","result")]
    require(stated==VERSIONS[-1][3],"review baseline")
    pool = stated | extra
    versions = {}
    for key,ref,nlines,known,_ in VERSIONS:
        remaining = query(universe,pool,known)
        parts = {}
        for g,view in memberships.items():
            roots = query(view,pool,known)
            parts[g] = dict(overlap=sorted(view & known), residual=sorted(roots))
        require(set().union(*(set(p["residual"]) for p in parts.values()))==remaining,
                "group overlap changed total")
        by_actor = {}
        for a in sorted(ledger.data["actors"]):
            all_a = ledger.restrict(universe,actor=a)
            selected = query(all_a,pool,known)
            if selected:
                by_actor[a] = dict(n=len(selected),roles=count_by(ledger,selected,"role"),
                                   ids=sorted(selected))
        require(sum(o["n"] for o in by_actor.values())==len(remaining),"label loss")
        rp = ledger.sc(remaining).to_dict()
        ledger.restore(rp,remaining)
        require(ledger.sc(set(rp["injected"])|known|docs|results).to_dict()==plan,"rejoined SC plan")
        loc = FIRST if ref=="b358e56d" else ledger.sources[ref]
        versions[key]=dict(source=loc["commit"],lines=nlines,blob=loc["blob"],stated=sorted(known),
                           stated_n=len(known),residual=len(remaining),residual_plan_sha256=digest(rp),
                           touched=sorted(g for g in names if parts[g]["overlap"]),by_group=parts,
                           by_actor=by_actor)
    # Incidence signatures and all minimal-cardinality sets covering the text's support.
    def touch(ids, graph=memberships):
        return sorted(g for g in names if graph[g] & set(ids))
    patterns = {i: touch([i]) for i in pool}
    covers = []
    for size in range(1,len(FULL)+1):
        covers = [x for x in combinations(sorted(FULL),size) if touch(x)==touch(FULL)]
        if covers: break
    links = {}
    for label,omit,skip in [("all",set(),set()), ("without_weak",WEAK,set()),
                            ("without_retro_links",RETRO,set()),("without_both",WEAK|RETRO,set()),
                            ("without_asa_request",set(),{"asa_request"})]:
        graph = {g:closure(ledger,g,omit,skip) for g in names}
        if label=="all":
            require(all(graph[g]==views[g] for g in names),"traversal")
        links[label]=dict(omitted=sorted(omit),skipped=sorted(skip),touched=touch(FULL,graph),
                          shared_extra={i:touch([i],graph) for i in extra if len(touch([i],graph))>1})
    # Exact reassignment under fixed actor and role counts. A diagnostic, not a p-value.
    strata=defaultdict(set)
    for i in pool:
        strata[rows[i]["actor"],rows[i]["role"]].add(i)
    parts = [list(combinations(sorted(v),len(v&FULL))) for v in strata.values() if v & FULL]
    control = Counter(len(touch(set().union(*c))) for c in product(*parts))
    alternatives={
        "frozen":pool,"all_records":universe,"merge_objective":pool-{"sc_objective"},
        "include_review_choices":pool | {"review","peeler_review","claude_ensemble_control_gap"},
        "remove_commissions_and_handoffs":{i for i in pool if rows[i]["role"] not in {"commission","handoff"}},
        "within_15_groups":{i for i in pool if patterns[i]}}
    sensitivity={k:[len(v&FULL),len(v)] for k,v in alternatives.items()}
    early={k:v.split() for k,v in EARLY.items()}
    before=set().union(*early.values())
    require(before<=extra and len(before)==sum(map(len,early.values())), "early dates")
    return dict(ledger_sha256=FROZEN,base=BASE,scope=names,excluded_groups=sorted(EXCLUDE),
                full_sc_plan_sha256=digest(plan),sc_view_hashes=snapshots,schema_comparison=schema,
                choices_sha256=hashlib.sha256((HERE/"choices.tsv").read_bytes()).hexdigest(),
                counts=count_by(ledger,universe,"preamble"),versions=versions,
                membership=patterns,minimum_covers=covers,link_sensitivity=links,
                matched_label_control=dict(control),unit_sensitivity=sensitivity,
                early_examples=early,n_early_examples=len(before),early_by_actor=count_by(ledger,before,"actor"),
                documentary=sorted(docs),outcomes=sorted(results),counterexample=exact_example(),
                translation=dict(forward=ur.forward.rules,backward=ur.backward.rules,
                                 query=expr,translated=forward,reverse=reverse,verified=n_checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--git",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if args.git or args.cache:
        print("Checked source files and ledger spans",sourcecheck(Ledger(),args.cache))
    out=analyse()
    data=json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    target=HERE/"preamble_results.json"
    if args.write:
        require(args.git or args.cache,"verify pinned sources before writing")
        target.write_text(data)
    else:
        require(data==target.read_text(),"results changed")
    print("strict schema test",out["schema_comparison"])
    for k,v in out["versions"].items():
        print(k,v["stated_n"],v["residual"],len(v["touched"]))
    print(out["unit_sensitivity"],out["matched_label_control"],out["translation"]["verified"])
