"""Compose and query documented SAN contributions. No historical authorship inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Ledger:
    def __init__(self, data=None):
        self.data = data if data is not None else json.loads((HERE / "attribution.json").read_text())
        self.rows = {r["id"]: r for r in self.data["records"]}
        self.outputs = self.data["outputs"]
        self.sources = self.data["sources"]
        require(len(self.rows) == len(self.data["records"]), "duplicate contribution ID")
        require(self.data["version"] == 1, "unsupported ledger")
        for ref, src in self.sources.items():
            require(re.fullmatch(r"[a-z0-9_]+", ref), "bad reference")
            require(re.fullmatch(r"[0-9a-f]{40}", src["commit"]), "unpinned source")
            require(src["url"] == "https://github.com/" + self.data["repository"]
                    + "/blob/" + src["commit"] + "/" + src["path"], "inconsistent URL")
        seen = set()
        for key, row in self.rows.items():
            require(row["actor"] in self.data["actors"], "unknown actor key")
            require((row["actor"] == "unknown") == (row["basis"] == "unresolved"), "unresolved")
            require(row["preamble"] in {"stated", "additional", "record", "result"}, "comparison")
            require(row["evidence"] and row["claim"] and row["role"], "unsupported claim")
            parents = self.parents(key)
            require(len(set(parents)) == len(parents) and set(parents) <= seen,
                    f"{key}: duplicate, cyclic, missing or out-of-order reference")
            for e in row["evidence"]:
                require(e["ref"] in self.sources and 1 <= e["first"] <= e["last"]
                        and re.fullmatch(r"[a-f0-9]{64}", e["span_sha256"]), "bad evidence")
            seen.add(key)
        require(all(self.outputs.values()) and self.compose(*self.outputs) == set(self.rows),
                "unreachable record")

    def parents(self, key):
        return [link["to"] for link in self.rows[key]["links"]]

    def compose(self, *names):
        """Union of documentary closures. An ID counts once even through several routes."""
        pending = [r for name in names for r in self.outputs[name]]
        seen = set()
        while pending:
            i = pending.pop()
            if i not in seen:
                seen.add(i)
                pending.extend(self.parents(i))
        return frozenset(seen)

    def restrict(self, ids, **fields):
        return frozenset(i for i in ids if all(self.rows[i][k] == v for k, v in fields.items()))

    def packet(self, ids):
        """Self-contained records plus pinned source locators for a selected set."""
        records = [self.rows[i] for i in sorted(set(ids))]
        refs = {e["ref"] for r in records for e in r["evidence"]}
        actors = {r["actor"] for r in records}
        return dict(records=records, sources={k: self.sources[k] for k in sorted(refs)},
                    actors={k: self.data["actors"][k] for k in sorted(actors)})

    def sc(self, ids):
        """SC semantic plan. Credits bind role and identity to a version of the evidence."""
        from san.visionary.semantic_composer import SemanticComposer, StructuralConcept
        concepts, credits = [], []
        for i in sorted(set(ids)):
            r = self.rows[i]
            # Neutral values for style axes without documentary semantics.
            concepts.append(StructuralConcept(
                i, "science", "hierarchical" if r["links"] else "discrete_atomic",
                "dual_nested", "branched_tree", .5, .5, .5,
                macro_invariants=(r["basis"],), injectable_motifs=(r["claim"],),
                medium_projections={"science": r["claim"]}))
            credits.append(self.credit(i))
        return SemanticComposer().compose(
            mode="orthogonal_fuse", inject=concepts, credits=credits, target_medium="science",
            context_gate="Retain each record once, including qualifications and unresolved credit.")

    def credit(self, i):
        r = self.rows[i]
        return "|".join([i, r["actor"], r["role"], r["basis"], digest(self.packet([i]))])

    def restore(self, plan, expected):
        """Read the provenance fields of a serialised plan against a separately pinned registry."""
        ids = sorted(set(expected))
        require(plan["injected"] == ids, "different record set or order")
        require(plan["credits"] == [self.credit(i) for i in ids], "credit or evidence mismatch")
        return self.packet(plan["injected"])

    def from_plan(self, plan, *names):
        """Read the named SC composition, then rebuild its documentary subgraph."""
        packet = self.restore(plan, self.compose(*names))
        by_id = {r["id"]: r for r in packet["records"]}
        sub = {**self.data, **packet,
               "records": [by_id[i] for i in self.rows if i in by_id],
               "outputs": {key: self.outputs[key] for key in names}}
        return Ledger(sub)

    def hasa(self):
        """Compile a provenance circuit with one independent marker variable per record."""
        from san.hasa.math_graph_projector import FiniteMathGraph, GraphOpNode
        keys = list(self.rows)
        nodes = [GraphOpNode(i, "var", var_idx=i) for i in range(len(keys))]
        roots = {}

        def add(inputs):
            i, *rest = inputs
            for other in rest:
                nodes.append(GraphOpNode(len(nodes), "add", (i, other)))
                i = len(nodes) - 1
            return i

        for j, i in enumerate(keys):
            roots[i] = add([j] + [roots[p] for p in self.parents(i)])
        outputs = {k: add([roots[i] for i in v]) for k, v in self.outputs.items()}
        top = add(list(outputs.values()))
        graph = FiniteMathGraph(kind="operator_dag", stage_tier="polynomial",
                                n_inputs=len(keys), nodes=nodes, root_id=top, max_fan_in=2,
                                target_er=0., measured_max_err=float("nan"),
                                measured_rmse=float("nan"), two_part_mdl_bits=0)
        return graph, outputs

    def decompose(self, graph, root):
        """Return unique marker support, ignoring path multiplicity."""
        from san.hasa.polynomial_hierarchy import extract_subgraph
        from san.hasa.polynomial_codec import decode_program, encode_program
        import numpy as np
        code = encode_program(extract_subgraph(graph, root))
        values = decode_program(code).eval_crystal_batch(np.eye(len(self.rows)))
        ids = frozenset(i for i, v in zip(self.rows, values, strict=True) if v > 0)
        return ids, code, int(values.max())

    def check_sources(self, cache=None):
        """Read immutable Git blobs or raw UTF-8 files in a cache keyed by source ref."""
        raw = {}
        for ref, s in self.sources.items():
            if cache is not None:
                b = (Path(cache) / ref).read_bytes()
            else:
                b = subprocess.check_output(["git", "show", s["commit"] + ":" + s["path"]])
            raw[ref] = b.decode("utf-8")
        unique = set()
        for r in self.rows.values():
            for e in r["evidence"]:
                k, a, b = e["ref"], e["first"], e["last"]
                lines = raw[k].split("\n")
                span = "\n".join(lines[a-1:b])
                require(b <= len(lines) and span.strip() and
                        hashlib.sha256(span.encode()).hexdigest() == e["span_sha256"],
                        f"source mismatch: {r['id']} {k}:{a}-{b}")
                unique.add((k, a, b))
        return raw, len(unique)


def languages():
    """urHASA receives primitive truth tables, not paired translations or historical labels."""
    from san.hasa.urhasa.terms import Language, Op
    from san.hasa.urhasa.writer import UrHASA
    left = Language.finite("sets", (0, 1), (
        Op("union", 2, lambda x, y: int(x or y)),
        Op("peel", 2, lambda x, y: int(x and not y)),
        Op("intersect", 2, lambda x, y: int(x and y))))
    right = Language.finite("Boolean ring", (0, 1), (
        Op("xor", 2, lambda x, y: (x + y) % 2), Op("mul", 2, lambda x, y: x * y)))
    return left, right, UrHASA.fit(left, right, max_ops=4, budget=800, rounds=2).require_total()


def evaluate_set(language, expr, universe, inputs):
    return frozenset(i for i in universe
                     if language.evaluate(expr, *(int(i in group) for group in inputs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="one or more output names")
    parser.add_argument("--actor")
    parser.add_argument("--role")
    parser.add_argument("--plan", action="store_true", help="emit the SC semantic plan")
    args = parser.parse_args()
    ledger = Ledger()
    keys = ledger.compose(*(args.names or ledger.outputs))
    matches = ledger.restrict(keys, **{k: v for k, v in vars(args).items()
                                       if v and k in ("actor", "role")})
    result = ledger.sc(matches).to_dict() if args.plan else ledger.packet(matches)
    print(json.dumps(result, ensure_ascii=False, indent=2))
