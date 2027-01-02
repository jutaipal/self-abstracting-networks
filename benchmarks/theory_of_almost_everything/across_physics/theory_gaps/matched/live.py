"""C controller and deterministic replay. No duration or condition passed to policy."""
from itertools import product
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from search import Engine, synthesis

HERE=Path(__file__).resolve().parent
ARMS=["ready","fresh","bypass"]
PROTOCOLS={"main":("main",0,1),"bypass":("bypass",2,1),
           "bypass0":("bypass",0,1),"unmatched":("bypass",2,0)}


def fixed(model):
    rows=model["rows"]
    idx={q.word[0]:q for q in synthesis(rows,model["radius"])}
    batch=[idx[tuple(q)] for q in model["fixed"]]
    labels=[c for c,_ in rows]
    def run(ask):
        values=[ask(q) for q in model["fixed"]]
        codes=Engine.compatible(labels,batch,values,radius=0)
        assert len(codes)<=1
        return codes[0] if codes else -1
    return run


def adaptive(model):
    def run(ask):
        node=model["tree"]
        while type(node)!=int:
            node=node[1+ask(node[0])]
        return node
    return run


def replay(seed,folder,program,policies):
    audit=folder/f"audit_{seed}.csv"
    if program:
        p=subprocess.Popen([str(program),str(seed),str(audit)],text=True,
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1)
        def emit(*fields):
            print(*fields,file=p.stdin,flush=True)
    else:
        with audit.open() as f:
            log=iter(list(csv.DictReader(f)))
    cases=list(product(PROTOCOLS,range(8,16),(0,1)))
    rng=np.random.default_rng(seed)
    answers=[]
    for i,j in enumerate(rng.permutation(len(cases))):
        protocol,b,c=cases[j]
        name,fee,mirror=PROTOCOLS[protocol]
        if program:
            emit(i,b,c,fee,mirror)
        else:
            times=[]
            for z in range(5):
                line=next(log)
                assert (int(line["id"]),line["method"],int(line["units"]))==(i,"cal",z)
                times.append(int(line["elapsed_ns"]))
            deadline=sorted(times)[2]*33//32
        for method in [i%2,1-i%2]:
            trace=[]
            def ask(q):
                arm,k=ARMS.index(q[0]),q[1]
                if program:
                    emit(method,arm,k)
                    bit=int(p.stdout.readline())
                else:
                    line=next(log)
                    assert [int(line[k]) for k in ("id","method","arm","units","deadline_ns")]==[
                        i,method,arm,k,deadline]
                    bit=int(line["bit"])
                    assert bit==int(int(line["elapsed_ns"])<=deadline)
                assert bit in (0,1)
                trace.append(str(bit))
                return bit
            call=policies[name][method](ask)
            answers.append([i,protocol,b,c,method,"".join(trace),call])
        if program: emit(2,0,0)
    if program:
        p.stdin.close()
        assert p.stdout.read()=="" and p.wait()==0
    else:
        assert next(log,None) is None
    return answers


def main():
    assert __debug__
    models=json.loads((HERE/"results/search.json").read_text())
    policies={k:(fixed(models[k]),adaptive(models[k])) for k in ["main","bypass"]}
    program=None
    if len(sys.argv)==2:
        folder=Path(sys.argv[1]).resolve()
        folder.mkdir()
        program=folder/"deadline"
        subprocess.run(["gcc","-std=c11","-Wall","-Wextra","-Werror","-O2",
                        str(HERE/"deadline.c"),"-o",str(program)],check=True)
        out=folder
    else:
        folder=HERE/"live"
        out=Path("live")
        out.mkdir(exist_ok=True)
    summary={}
    for seed in [862103,862141]:
        answers=replay(seed,folder,program,policies)
        with (out/f"decisions_{seed}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["case","protocol","b","shared","method","bits","call"])
            w.writerows(answers)
        for k,m in product(PROTOCOLS,[0,1]):
            q=[r for r in answers if r[1]==k and r[4]==m]
            assert len(q)==16
            row=[sum(r[3]==r[6] for r in q),sum(r[3]==0 and r[6]==1 for r in q),
                 sum(r[3]==1 and r[6]==0 for r in q),sum(r[6]==-1 for r in q)]
            assert sum(row)==16
            summary[f"{seed}_{k}_{m}"]=row
    (out/"summary.json").write_text(json.dumps(summary,indent=1)+"\n")
    print("One-bit decisions verified for 128 paired cases.")


if __name__=="__main__":
    main()
