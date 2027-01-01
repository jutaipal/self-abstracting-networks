"""Fit donor and recipient MLPs on disjoint rows. Freeze vocabularies first."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
from scipy.spatial.distance import cdist

from benchmarks.float_primitives.pilot import sha,store
from benchmarks.neural_graph.train import fit,dataset
from san.hasa import DenseReLU,read_archive,write_archive,read_pairs
from san.hasa.primitive_transfer import learn_vocabulary,Vocabulary

ARCHIVE = Path(__file__).resolve().parents[1]/"float_primitives"/"results"
DONORS = range(75101,75105)
TARGETS = range(75201,75209)


def blocks():
    (train,val,test),indices = dataset()
    sets = {}
    splits = {"test":indices["test"]}
    for name,(x,y) in [("train",train),("validation",val)]:
        n = len(x)//2
        keep = cdist(x[:n],np.vstack([x[n:],test[0]])).min(1)>10
        sets["donor_"+name] = (x[:n][keep],y[:n][keep])
        sets["target_"+name] = (x[n:],y[n:])
        splits["donor_"+name] = np.array(indices[name][:n])[keep].tolist()
        splits["target_"+name] = indices[name][n:]
    sets["test"] = test
    minima = {}
    for i,(key,(x,_)) in enumerate(sets.items()):
        for other in list(sets)[:i]:
            distance = float(cdist(x,sets[other][0]).min())
            if distance<=10 or set(splits[key])&set(splits[other]):
                raise ArithmeticError("overlapping data")
            minima[key+"__"+other] = distance
    return sets,dict(indices=splits,min_distance=minima)


def shuffle(model,seed):
    rng = np.random.default_rng(seed)
    w = tuple(np.stack([rng.permutation(col) for col in layer.T],axis=1)
              for layer in model.weights)
    for a,b in zip(w,model.weights):
        np.testing.assert_array_equal(np.sort(a,axis=0),np.sort(b,axis=0))
    return DenseReLU(w,model.biases,model.divisor)


def old_vocabulary():
    programs,models = [],[]
    for seed in [74101,74102,74103,74104,74201,74202,74203,74204]:
        with zipfile.ZipFile(ARCHIVE/(str(seed)+".zip")) as f:
            models.append(read_archive(f.read("source.snr")))
        with zipfile.ZipFile(ARCHIVE/(str(seed)+"_guard.zip")) as f:
            programs.append(read_pairs(f.read("model.fpg")))
    return learn_vocabulary(models,previous=programs)


def dictionaries(root):
    table = json.loads((root/"books.json").read_text())
    books = {}
    for key,row in table.items():
        book = Vocabulary(np.array(row["slopes"],np.float32),tuple(row["sizes"]))
        if sha(book.code())!=row["sha"]:
            raise ArithmeticError("dictionary mismatch")
        books[key] = book
    return books


def network(root,seed):
    return read_archive((root/(str(seed)+".snr")).read_bytes())


def run(root):
    root.mkdir(exist_ok=True,parents=True)
    data,manifest = blocks()
    store(root/"splits.json",manifest)
    records = {}
    for role,seeds in (("donor",DONORS),("target",TARGETS)):
        trained = []
        for seed in seeds:
            net,history = fit(data[role+"_train"],data[role+"_validation"],seed)
            blob,_ = write_archive(net)
            (root/(str(seed)+".snr")).write_bytes(blob)
            records[str(seed)] = dict(role=role,history=history,sha=sha(blob))
            trained.append(read_archive(blob))
        if role=="donor":
            shuffled = [shuffle(m,s+90000) for m,s in zip(trained,seeds)]
            books = dict(transfer=learn_vocabulary(trained),
                         shuffled=learn_vocabulary(shuffled),archive=old_vocabulary())
            store(root/"books.json",{k:dict(slopes=b.slopes.tolist(),sizes=b.sizes,
                  sha=sha(b.code())) for k,b in books.items()})
            print("frozen donors",[(k,v.sizes) for k,v in books.items()],flush=True)
        store(root/"training.json.gz",records)
        print("stored",role,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
