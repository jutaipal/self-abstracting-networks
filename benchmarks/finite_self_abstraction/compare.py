"""Check saved benchmark output, allowing differences only in the two clock fields."""
import json
import sys
from pathlib import Path
def stripped(x):
    if isinstance(x, dict):
        return {k: stripped(v) for k, v in x.items()
                if k not in {"mean_wall_ms", "wall_seconds_total"}}
    if isinstance(x, list):
        return [stripped(v) for v in x]
    return x

def compare(a,b,where="$"):
    if type(a) is not type(b):
        raise ValueError(f"Different types at {where}")
    if isinstance(a, dict):
        if a.keys()!=b.keys():
            raise ValueError(f"Different keys at {where}: {a.keys() ^ b.keys()}")
        for k in a:
            compare(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        if len(a)!=len(b):
            raise ValueError(f"Different lengths at {where}")
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,f"{where}[{i}]")
    elif a!=b:
        raise ValueError(f"Different values at {where}: {a} vs {b}")

if __name__=="__main__":
    left,right=[stripped(json.loads(Path(p).read_text())) for p in sys.argv[1:]]
    compare(left,right)
    print("All saved fields agree exactly after removing mean_wall_ms and wall_seconds_total.")
