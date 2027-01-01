"""Pinned whole maps from SAN math-graph-neural-pilot e95acd5. Keep self contacts."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = "https://raw.githubusercontent.com/"
FILES = {
    "worm": ("ConnOrdered_040903.mat",
             ROOT+"openworm/VarshneyEtAl2011/3c684013b636d356b133a9bda09fbe27b79b7cbb/ConnOrdered_040903.mat",
             "bd05af64c7d8c14ff44988e0f009b45d1ebe7db0b7194fff341fc4885cc91d38"),
    "fly": ("S1.zip",
            ROOT+"brain-networks/larval-drosophila-connectome/15e065f5c29f08c96ccd64ea8fe0f51510629009/Supplementary-Data-S1.zip",
            "8c1f43809ed5d527ba61b154e377cc21da26383a75eda8aab85ce05607a72a4c"),
}


def load(folder, name):
    if name not in ("worm", "gap", "fly", "all"):
        raise ValueError(name)
    worm = name in ("worm", "gap")
    filename, url, digest = FILES["worm" if worm else "fly"]
    path = Path(folder)/filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if worm:
        d = loadmat(path, simplify_cells=True)
        w = d["A_init_t_ordered" if name == "worm" else "Ag_t_ordered"].toarray()
        ids = d["Neuron_ordered"]
        if name == "gap":
            np.testing.assert_array_equal(w, w.T)
    else:
        with ZipFile(path) as archive:
            def table(stem):
                with archive.open("Supplementary-Data-S1/"+stem+".csv") as f:
                    return pd.read_csv(f, index_col=0)
            df = table(("ad" if name == "fly" else "all-all")+"_connectivity_matrix")
            df.columns = df.columns.astype(int)
            ids = df.index
            assert df.columns.is_unique and set(df.columns) == set(ids)
            w = df.loc[:, ids].to_numpy()
            ins = table("inputs").loc[ids]
            total = ins.dendrite_input if name == "fly" else ins.dendrite_input + ins.axon_input
            assert np.corrcoef(w.sum(0), total)[0, 1] > .93
    ids = tuple(map(str, ids))
    assert len(set(ids)) == len(ids) == (279 if worm else 2952)
    assert w.shape == (len(ids), len(ids)) and np.array_equal(w, w.astype(np.uint8))
    return ids, np.ascontiguousarray(w, dtype=np.uint8)
