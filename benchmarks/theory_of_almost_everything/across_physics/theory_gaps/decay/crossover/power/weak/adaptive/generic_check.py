"""Independent, unlabeled product search with all three versions at alpha .05."""
import csv
from copy import deepcopy
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import binomtest
from san.hasa.topology import ReversibleTopologicalPeeler
from san.hasa.serial_topology import SerialTopologicalPeeler, AdaptiveTopologicalPeeler

VERSIONS = (("original",ReversibleTopologicalPeeler),("fixed",SerialTopologicalPeeler),
            ("adaptive",AdaptiveTopologicalPeeler))
LAWS = (("white",()),("ar1",(.92,)),("ar2",(0.,.84)))


def generate(seed,law):
    # Independent innovations for each coordinate, residual and split.
    rng = np.random.default_rng(seed)
    scale = np.sqrt(1-sum(v*v for v in law))
    for _ in range(3):
        z = lfilter([scale],[1.,*[-v for v in law]],rng.normal(size=(384,3)),axis=0)[192:]
        yield z[:,:2],z[:,2]


def opened(cls,X):
    m = cls().fit(X[:64])
    np.testing.assert_allclose(m.reconstruct(),m.X_std_train_,atol=1e-10)
    for i in list(m.signal_components_):
        assert m.unpeel(i)
    assert sorted(m.dormant_indices_)==[0,1]
    np.testing.assert_allclose(m.reconstruct(),m.X_std_train_,atol=1e-10)
    return m


def main():
    with open("generic.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("noise seed amplitude method any_call product proposals".split())
        for j,(kind,law) in enumerate(LAWS):
            for seed in range(720000+1000*j,720128+1000*j):
                folds = list(generate(seed,law))
                models = [(k,opened(cls,folds[0][0])) for k,cls in VERSIONS]
                for amp in (0.,.25,.7):
                    args = [v for x,r in folds for v in (x,r+amp*x[:,0]*x[:,1])]
                    for k,m in models:
                        report = deepcopy(m).recover_from_dormant(*args,retention_budget_B=4,confirm_alpha=.05)
                        product = any(rec.kind=="dormant_pair_prod" for rec in report.recovered)
                        w.writerow([kind,seed,amp,k,int(bool(report.recovered)),int(product),
                                    report.n_candidates_proposed_to_confirm])
            print(kind,flush=True)
    x = pd.read_csv("generic.tsv",sep="\t")
    out = []
    for (law,amp),g in x.groupby(["noise","amplitude"]):
        metric = "any_call" if amp==0 else "product"
        a = g.pivot(index="seed",columns="method",values=metric)
        assert len(a)==128 and a.notna().all().all()
        plus = int((a.adaptive>a.original).sum())
        minus = int((a.adaptive<a.original).sum())
        p = binomtest(plus,plus+minus).pvalue if plus+minus else 1.
        out.append(dict(noise=law,amplitude=amp,metric=metric,n=len(a),**a.sum().to_dict(),
                        more=plus,fewer=minus,discordance_p=p))
    pd.DataFrame(out).to_csv("generic_summary.tsv",sep="\t",index=False,float_format="%.9g")


if __name__=="__main__":
    main()
