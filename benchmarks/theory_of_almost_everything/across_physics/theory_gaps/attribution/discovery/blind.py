"""Blind inference. No imports from sample or score, no answer key or triples."""
import csv
import json
from pathlib import Path
from san.hasa.urhasa.replay import infer, probes


def read(path):
    with open(path) as fp:
        return [list(map(int,row)) for row in csv.reader(fp)]


def calls(counts,exp):
    words = probes(7)
    data = dict(zip(words,counts,strict=True))
    res = infer(7,data,2**exp)
    out = {"fit":res}
    if exp==25:
        for k,options in (("perfect",{"perfect":True}),("floor0",{"floor":0})):
            out[k] = infer(7,data,2**exp,**options)["status"]
    return out


def main():
    assert [list(x) for x in probes(7)]==json.loads(Path("survey.json").read_text())["words"]
    for exp in (12,16,20,22,25):
        out = [calls(row,exp) for row in read(f"n{exp}.csv")]
        if exp==25:
            for entry,row,repeats in zip(out,read("n25.csv"),read("sticky.csv"),strict=True):
                data = dict(zip(probes(7),row,strict=True))
                data.update({(i,i):v for i,v in enumerate(repeats)})
                entry["sticky"] = infer(7,data,2**exp)["status"]
        Path(f"fit{exp}.jsonl").write_text("".join(json.dumps(o,separators=(",",":"))+"\n"
                                                        for o in out))


if __name__=="__main__":
    main()
