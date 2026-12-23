"""Small independent check after development. Separate from Linux seeds."""
from pathlib import Path
from experiment import PILOT
from run import run
from report import report

if __name__=="__main__":
    out = Path("check_4501")
    run(out,1,[PILOT[i] for i in (0,1,3,4)],4501,16,
        ("all_gate","soft_gate","warm_once","warm"))
    report(out)
