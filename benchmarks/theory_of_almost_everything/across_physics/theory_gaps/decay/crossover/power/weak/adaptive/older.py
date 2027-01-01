"""Exploratory check of all pre-target records, including the FRME alarm."""
import csv
from bench import historical, catalog, transfers, panels
from run_panels import ROOT, CrossingPeelers, combine


def main():
    reg,frames = catalog()
    for keys in transfers(reg,frames):
        site = keys[0][0]
        p = panels([frames[k] for k in keys],"concurrent")
        cache = CrossingPeelers(p[:3])
        with (ROOT/(site+"_history.tsv")).open() as f,open(site+"_older.tsv","w") as out:
            w = csv.writer(out,delimiter="\t",lineterminator="\n")
            w.writerow("site cohort seed truth amp kind baseline adaptive strict combined".split())
            for row,(key,data,prior,_) in zip(csv.DictReader(f,delimiter="\t"),historical(p,site),strict=True):
                assert key==(row["cohort"],int(row["seed"]),row["truth"],float(row["amp"]),row["kind"])
                assert row["prior"]==prior
                base = row["primary"]
                a = cache.evaluate(data[:3],("adaptive",))[0]
                w.writerow([site,*key,base,a["adaptive"],combine(base,a["adaptive_strict"]),
                            combine(base,a["adaptive"])])
        print(site,flush=True)


if __name__=="__main__":
    main()
