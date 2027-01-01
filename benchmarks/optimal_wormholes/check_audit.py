"""Check the coverage and output of the Lean axiom report."""
from pathlib import Path
import re
import sys

modules = ("OptimalWormhole","Synthesis","Deployment","Counterfactual","Examples","PriceLimit")
expected = []
for module in modules:
    source = Path(module+".lean").read_text()
    namespace = re.search(r"^namespace (\S+)", source, re.M)[1]
    assert not re.search(r"\b(sorry|admit|axiom|native_decide|unsafe)\b", source)
    expected.extend(namespace+"."+n for n in re.findall(r"^theorem (\S+)", source, re.M))

report = Path(sys.argv[1]).read_text()
lines = re.findall(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])", report)
assert [n for n, _ in lines] == expected
used = set()
for _, text in lines:
    used.update(s.strip() for s in text.split(",") if s.strip())
assert used <= {"propext", "Classical.choice", "Quot.sound"}, used
print("Audited", len(expected), "theorem declarations. Standard dependencies", sorted(used))
