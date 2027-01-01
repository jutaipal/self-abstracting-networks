"""Call zero-argument test functions directly, with normal assertions."""
from pathlib import Path
import runpy
import inspect
import sys
from tempfile import TemporaryDirectory
import traceback
assert __debug__
total=fail=0
for p in sys.argv[1:]:
    mod=runpy.run_path(p)
    for n,fn in mod.items():
        if n.startswith("test_") and inspect.isfunction(fn):
            total+=1
            try:
                if list(inspect.signature(fn).parameters)==["tmp_path"]:
                    with TemporaryDirectory() as tmp:
                        fn(Path(tmp))
                else:
                    fn()
                print("PASS",n)
            except Exception:
                print("FAIL",n)
                traceback.print_exc()
                fail+=1
print(f"{total-fail}/{total} passed")
sys.exit(int(fail>0))
