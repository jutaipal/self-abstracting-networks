"""Exploratory generic ablation. Keep the residual test but disable whitening."""
import csv
from copy import deepcopy
import pandas as pd
from generic_check import LAWS, generate, opened
from san.hasa.serial_topology import SerialTopologicalPeeler


class NoWhitening(SerialTopologicalPeeler):
    orders = (0,)


def main():
    with open("no_filter.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("noise seed amplitude any_call product".split())
        for j,(law,coef) in enumerate(LAWS):
            for seed in range(720000+j*1000,720128+j*1000):
                folds = list(generate(seed,coef))
                template = opened(NoWhitening,folds[0][0])
                for amp in (0.,.25,.7):
                    args = [z for x,r in folds for z in (x,r+amp*x[:,0]*x[:,1])]
                    result = deepcopy(template).recover_from_dormant(*args,retention_budget_B=4,confirm_alpha=.05)
                    product = any(d.kind=="dormant_pair_prod" for d in result.recovered)
                    w.writerow([law,seed,amp,int(bool(result.recovered)),int(product)])
    a = pd.read_csv("no_filter.tsv",sep="\t")
    print(a.groupby(["noise","amplitude"])[["any_call","product"]].sum())


if __name__=="__main__":
    main()
