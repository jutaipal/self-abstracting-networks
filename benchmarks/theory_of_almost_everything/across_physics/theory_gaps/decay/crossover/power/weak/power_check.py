"""Design-only approximation for the Gaussian weak alternatives."""
import csv

import numpy as np
from scipy.stats import norm

from iron import catalog, transfers
from transfer import panels
from san.hasa.innovation_response import TERMS


def main():
    threshold = norm.isf(2**-17)
    reg,frames = catalog()
    with open("information.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("site term training_sd info standardized_shift threshold ideal_power".split())
        for keys in transfers(reg,frames):
            dev = panels([frames[k] for k in keys],"concurrent")[:3]
            scale = np.std(dev[0][2])
            def ss(edge):
                total = 0.
                for s,d,x,_ in dev:
                    u = x[(s==edge[0])&(d==edge[1])]
                    total += np.sum((u-u.mean())**2)
                return total
            for term,other in zip(TERMS,((1,0),(0,1)),strict=True):
                info = 1/(1/ss((0,0))+1/ss(other))
                mu = 2*.15*np.sqrt(info)/scale
                chance = norm.sf(threshold-mu)+norm.sf(threshold+mu)
                w.writerow([keys[0][0],term,scale,info,mu,threshold,chance])


if __name__=="__main__":
    main()
