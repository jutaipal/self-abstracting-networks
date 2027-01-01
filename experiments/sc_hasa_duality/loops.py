"""Finite contract checks, no fitting to prediction targets or LLM calls."""
from __future__ import annotations

import hashlib
import importlib.util
import itertools as it
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 270101
NLOOP = 8
TOL = 1e-10
CONCEPTS = ("autoseed", "biophysics", "hierarchical_self_abstractor", "splintered_hyperspheres")
MODES = ("nested_inject", "contrast_peel")
PROGRAMS = [(i, j, m) for i, j in it.permutations(CONCEPTS, 2) for m in MODES]
SOURCES = {}


def module(name, file):
    # These three pinned modules are standalone. Avoid optional package imports.
    path = ROOT / file
    SOURCES[file] = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    lib = importlib.util.module_from_spec(spec)
    sys.modules[name] = lib
    spec.loader.exec_module(lib)
    return lib


sc_mod = module("audit_sc", "san/visionary/semantic_composer.py")
top = module("audit_peel", "san/hasa/topology.py")
fc = module("audit_frame", "san/hasa/frame_consolidator.py")
sc = sc_mod.SemanticComposer()


def blueprint(program):
    i, j, mode = program
    return sc.compose(base=sc.library[i], inject=[sc.library[j]], mode=mode,
                      target_medium="science")


def fibre_index():
    counts, ranks = {}, {}
    for p in PROGRAMS:
        key = tuple(blueprint(p).target_vector_7d)
        ranks[p] = counts.get(key, 0)
        counts[key] = ranks[p] + 1
    return counts, ranks


FIBRES, RANKS = fibre_index()


def project(bp, view, wrong=False):
    # Explicit side information, taken from the actual blueprint.
    row = list(bp.target_vector_7d)
    if "arg" in view.split("_"):
        row.extend(bp.injected_concepts[0].to_vector())
    if "mode" in view.split("_"):
        row.append(float((bp.mode == "contrast_peel") != wrong))
    if view in ("target_tag2", "target_tag3"):
        key = (bp.base_concept.name, bp.injected_concepts[0].name, bp.mode)
        # Low bits of the rank within the fibre, transmitted explicitly.
        row.extend((RANKS[key] >> bit) & 1 for bit in range(int(view[-1])))
    return row


def encode(ids, view, wrong=False):
    return np.array([project(blueprint(PROGRAMS[i]), view, wrong) for i in ids])


def decode(rows, book):
    # Equal rows share the same nearest code. Ties use catalogue order,
    # never the query index or oracle identity.
    distances = np.sum((rows[:, None, :] - book[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def passage(X, how):
    if how == "bypass":
        return X.copy(), 0, 0.0, 0.0
    peel = top.ReversibleTopologicalPeeler(alpha=0.15, gate="bh_fdr",
                                           audit_each_topology=False)
    peel.fit(X)
    mu, sd = peel.mu_train_, peel.sd_train_
    restored = peel.reconstruct()
    n = len(peel.signal_components_)
    if n == 0:
        raise AssertionError("Vacuous peeler test")
    raw_err = float(np.max(np.abs((restored * sd + mu) - X)))
    read = restored if how == "full" else restored - peel.residual_X_
    # Move every component back to the residual. Total must not change.
    drift = 0.0
    for mid in list(peel.signal_components_):
        if not peel.unpeel(mid):
            raise AssertionError(mid)
        drift = max(drift, float(np.max(np.abs(peel.reconstruct() - restored))))
    if max(drift, raw_err) > TOL:
        raise AssertionError((drift, raw_err))
    return read * sd + mu, n, raw_err, drift


def exercise(view, how, order):
    # This is codec inversion on an enumerated dictionary, not generalization.
    book = encode(range(len(PROGRAMS)), view)
    n_unique = len(np.unique(book, axis=0))
    expected_dims = {"target": 7, "target_mode": 8, "target_arg": 14,
                     "target_tag2": 9, "target_tag3": 10, "target_arg_mode": 15}
    if book.shape != (len(PROGRAMS), expected_dims[view]):
        raise AssertionError((view, book.shape))
    current = order.copy()
    records = []
    for step in range(NLOOP):
        X = encode(current, view)
        rows, manifolds, raw_err, drift = passage(X, how)
        new = decode(rows, book)
        regenerated = encode(new, view)
        err = np.max(np.abs(regenerated - X), axis=1)
        records.append(dict(step=step + 1, peeled=manifolds,
                            peeler_error=raw_err, unpeel_drift=drift,
                            read_error=float(np.max(np.abs(rows - X))),
                            object_failures=int((err > TOL).sum()),
                            recipe_failures=int(np.sum(new != order)),
                            recipes_changed=int(np.sum(new != current)),
                            # Reorder only for reporting after decoding.
                            decoded=new[np.argsort(order)].tolist()))
        if how != "discard_residual":
            if np.any(err > TOL) or int(np.sum(new == order)) != n_unique:
                raise AssertionError(records[-1])
            if step and np.any(current != new):
                raise AssertionError("non-idempotent normalization")
        current = new
    return dict(view=view, width=book.shape[1], method=how, unique=n_unique, cycles=records)


def catalogue():
    names = ("target", "target_mode", "target_arg", "target_tag2", "target_tag3", "target_arg_mode")
    ids = np.arange(len(PROGRAMS))
    order = np.random.default_rng(SEED).permutation(ids)
    bps = [blueprint(p) for p in PROGRAMS]
    # Anchor on the action specified by the emitted rule, independent of the
    # numeric adapter. Check the injected concept against the original request.
    anchor = []
    for bp, (_, j, mode) in zip(bps, PROGRAMS):
        rule = bp.nested_injection_rules[0]
        wanted = "PEEL / SUBTRACT" if mode == "contrast_peel" else "Orthogonally nest"
        if not rule.startswith(wanted) or f"[{j}]" not in rule:
            raise AssertionError(rule)
        anchor.append(int(rule.startswith("PEEL / SUBTRACT")))
    full = encode(ids, names[-1])
    wrong = encode(ids, names[-1], wrong=True)
    sham = decode(wrong[order], wrong)
    swaps = dict(recipe_errors=int(np.sum(sham != order)),
                 reconstruction_errors=int(np.sum(np.any(wrong[sham] != wrong[order], axis=1))),
                 rule_disagreements=int(np.sum(wrong[:, -1] != anchor)))
    if swaps != dict(recipe_errors=0, reconstruction_errors=0, rule_disagreements=len(ids)):
        raise AssertionError(swaps)
    if np.any(full[:, -1] != anchor):
        raise AssertionError("incorrect polarity")
    trials = []
    for view in names:
        ref = exercise(view, "bypass", ids)
        loop = exercise(view, "full", order)
        for x, y in zip(ref["cycles"], loop["cycles"]):
            if x["decoded"] != y["decoded"]:
                raise AssertionError("permuted peeler changed the canonical answer")
        trials.extend((ref, loop))
    trials.append(exercise(names[-1], "discard_residual", order))
    if sorted(FIBRES.values()) != [6]*4 or len(np.unique(encode(ids, "target_tag3"), axis=0)) != len(ids):
        raise AssertionError("catalogue or tag coverage changed")
    return dict(programs=PROGRAMS, rows=full.tolist(), order=order.tolist(),
                fibre_sizes=list(FIBRES.values()), ranks=[RANKS[p] for p in PROGRAMS],
                rule_witnesses=[b.nested_injection_rules[0].split("]")[0] + "]" for b in bps],
                matched_wrong_conventions=swaps, trials=trials)


def frames():
    # Derive commitments from truth tables, never from operator names.
    # Test all 16 binary operations and both reversible two-symbol maps.
    pairs = list(it.product((0, 1), repeat=2))
    tables = ["".join(map(str, t)) for t in it.product((0, 1), repeat=4)]
    keys = [f"{x}{y}" for x, y in pairs]
    checks = []
    for a, b in it.product(tables, repeat=2):
        backward = fc.ProofRoute("object", "fixed", dict(zip(keys, [x == "1" for x in b])), 1, 0)
        alternatives, valid = [], []
        for flip in (0, 1):
            # C and D are equal for these involutions. Assess cycles in both directions.
            def code(x):
                return x ^ flip
            if any(code(code(x)) != x for x in (0, 1)):
                raise AssertionError("round trip")
            transported = [code(int(a[2 * code(x) + code(y)])) for x, y in pairs]
            forward = fc.ProofRoute(str(flip), "recode", dict(zip(keys, map(bool, transported))),
                                    1 + flip, 0)
            alternatives.append(forward)
            # Independent executable check in the original input coordinates.
            matches = all(code(int(a[2*x+y])) == int(b[2*code(x)+code(y)]) for x,y in pairs)
            nframes = fc.analyze_fixed_routes({"forward": forward, "backward": backward})[0]
            if nframes != (1 if matches else 2):
                raise AssertionError((a, b, flip))
            valid.append(matches)
        portfolios = [fc.MechanismPortfolio("forward", alternatives, "0"),
                      fc.MechanismPortfolio("backward", [backward])]
        # Cheapest defaults always feasible. Costs are test fixtures.
        outcomes = []
        for budget in (2, 3):
            report = fc.SelfAbstractingFrameConsolidator().consolidate(
                portfolios, total_budget_bits=budget, er_max=0)
            expected = 1 if any(valid[:budget-1]) else 2
            if report.n_frames_required != expected or report.total_mdl_bits > budget:
                raise AssertionError((a,b,budget,report))
            outcomes.append(report.n_frames_required)
        checks.append([a,b,*map(int,valid),*outcomes])
    return dict(columns=["source","target","identity_ok","flip_ok","frames_at_2","frames_at_3"],
                truth_table_order=keys, checks=checks,
                ordered_pairs=len(checks), reversible_trials=2*len(checks),
                commuting_trials=sum(c[2]+c[3] for c in checks),
                pairs_aligned_at_2=sum(c[4]==1 for c in checks),
                pairs_aligned_at_3=sum(c[5]==1 for c in checks))


def tolerance():
    demands = list(it.product([None, 0, 1, 2, 3, 4], repeat=2))
    candidates = list(it.product(range(5), repeat=2))
    counts = []
    for e in range(4):
        good = 0
        for a,b in it.product(demands, repeat=2):
            prediction = all(x is None or y is None or abs(x-y) <= 2*e for x,y in zip(a,b))
            feasible = any(all(v is None or abs(v-f[i]) <= e
                               for d in (a,b) for i,v in enumerate(d)) for f in candidates)
            if prediction != feasible:
                raise AssertionError((a,b,e))
            good += int(feasible)
        counts.append(dict(e=e, feasible=good, checked=len(demands)**2))
    return counts


if __name__ == "__main__":
    result = dict(seed=SEED, loops=NLOOP, tolerance=TOL, source_sha256=SOURCES,
                  catalogue=catalogue(), algebra=frames(), interval_checks=tolerance())
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
