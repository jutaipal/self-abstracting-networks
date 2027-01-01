"""Information in the published lab contrasts and a field seasonality stress test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iron import catalog, transfers
from transfer import transfer


def lab_design():
    # Ware et al. 2015, sections II and IV. Unit is percent per degree C.
    # The two wheels have different physical specimens, including two Co-60 disks.
    out = {}
    for label, n, temp in [("GM",4,.004),("NaI",2,-.002)]:
        sites = np.repeat(np.eye(5), n, axis=0)
        counters = np.tile(np.eye(n), (5,1))
        A = np.column_stack([sites,counters])
        # No aggregation weights are needed. Every row gives the same
        # response in either construction, hence so does any weighted mean.
        source = A @ np.r_[np.full(5,temp),np.zeros(n)]
        detector = A @ np.r_[np.zeros(5),np.full(n,temp)]
        np.testing.assert_array_equal(source,detector)
        eff = int(np.linalg.matrix_rank(A))
        assert eff == 5+n-1
        out[label] = dict(published_percent_per_C=temp, potential_pairs=5*n,
                          potential_rank=eff, fixed_pressure_summaries=1,
                          source_only_prediction=float(source[0]),
                          detector_only_prediction=float(detector[0]))
    return out


def main():
    reg, frames = catalog()
    out = dict(lab=lab_design(), matched_months={})
    for j,keys in enumerate(transfers(reg,frames)):
        dfs = [frames[k] for k in keys]
        mo = [pd.to_datetime(f.time,unit="s").dt.month for f in dfs]
        keep = sorted(set.intersection(*map(set,mo)))
        same = [f.loc[m.isin(keep)] for f,m in zip(dfs,mo)]
        sizes = [len(f) for f in same]
        entry = dict(keys=keys, months=keep, sizes=sizes)
        if min(sizes)>=120:
            result = transfer(same, "concurrent", 402100+j, .05/6)
            entry["comparison"] = result
            print(keys[0], keep, sizes, result["prior_slopes"], result["observed_slope"], result["rmse"])
        else:
            print(keys[0], keep, sizes, "insufficient")
        out["matched_months"][keys[0][0]] = entry
    Path("support.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
