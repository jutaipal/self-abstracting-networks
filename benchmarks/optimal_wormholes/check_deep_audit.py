"""Verify complete axiom audit for the deeper search extension."""
import re
import sys
from pathlib import Path

expected = []
for name in ["DeepRoute","DeepExact","DeepPrice","DeepGate","DeepProof","DeepEconomics"]:
    source = Path(name+".lean").read_text()
    assert not re.search(r"\b(sorry|admit|axiom|unsafe|native_decide)\b", source)
    expected.extend("Wormhole.Nested.Deep."+n for n in re.findall(r"^theorem (\S+)",source,re.M))
audit = Path(sys.argv[1]).read_text()
lines = re.findall(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",audit)
assert [n for n,_ in lines] == expected
used = {s.strip() for _,raw in lines for s in raw.split(",") if s.strip()}
assert used <= {"Classical.choice","Quot.sound","propext"}, used
print("Deeper search results audited",len(lines),"dependencies",sorted(used))
