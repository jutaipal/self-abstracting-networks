"""Verify complete axiom audit for the schedule extension."""
import re
import sys
from pathlib import Path

expected = []
for name in ["Checkpoint","CheckpointCount","CheckpointGame","ScheduleLive","ScheduleEconomic"]:
    source = Path(name+".lean").read_text()
    assert not re.search(r"\b(sorry|admit|axiom|unsafe|native_decide)\b", source)
    scope = "Economic." if name=="ScheduleEconomic" else ""
    expected.extend("Wormhole.Nested.Checkpoint."+scope+n for n in re.findall(r"^theorem (\S+)",source,re.M))
audit = Path(sys.argv[1]).read_text()
lines = re.findall(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",audit)
assert [n for n,_ in lines] == expected
used = {s.strip() for _,raw in lines for s in raw.split(",") if s.strip()}
assert used <= {"Classical.choice","Quot.sound","propext"}, used
print("Schedule results audited",len(lines),"dependencies",sorted(used))
