"""Measure the one-time reference decoder extension above the installed RTP1 library."""
import ast
import math
from pathlib import Path
import sys
import zlib

from .prepare import PANELS, read, store, sha


def run(out):
    source = (Path(__file__).resolve().parents[2]/"san"/"hasa"/"recipient_transfer.py").read_text()
    names = {"_validate","_recipe","_context","_feature","_decode_rows","_read_layer","decode_recipient"}
    selected = [n for n in ast.parse(source).body if
                isinstance(n,(ast.Import,ast.ImportFrom)) or getattr(n,"name","") in names]
    if names!={n.name for n in selected if isinstance(n,ast.FunctionDef)}:
        raise ValueError("reference source changed")
    text = "\n\n".join(ast.get_source_segment(source,n) for n in selected)
    compile(text,"recipient_reference.py","exec")
    raw = text.encode()
    packed = zlib.compress(raw,9)
    cost = 4+len(packed)
    if zlib.decompress(packed)!=raw:
        raise ArithmeticError("source compression changed")
    result = dict(decoder_bytes=len(raw),framed_zlib=cost,source_sha=sha(raw),
                  full_module_zlib=4+len(zlib.compress(source.encode(),9)),totals={})
    tables = [read(out/f"{panel}_bills.json.gz") for panel in PANELS if panel!="random_labels"]
    for kind in ("primary","coarse","fine","exact"):
        pairs = [(r[kind]["local"]["bytes"],r[kind]["online"]["bytes"])
                 for table in tables for r in table.values()]
        savings = [a-b for a,b in pairs]
        total = sum(savings)
        result["totals"][kind] = dict(local=sum(a for a,b in pairs),online=sum(b for a,b in pairs),
                saving=total,wins=sum(v>0 for v in savings),net=total-cost,
                min=min(savings),max=max(savings),net_per_model=total/len(pairs),
                break_even=math.floor(cost*len(pairs)/total)+1 if total>0 else None)
    print(result)
    store(out/"language_cost.json",result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
