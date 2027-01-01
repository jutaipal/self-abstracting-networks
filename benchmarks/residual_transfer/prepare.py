"""Create independent-seed checkpoints, verify old ones and freeze lattice targets."""
from pathlib import Path
import gzip
import json
import sys
import zipfile

import numpy as np

from san.hasa import read_archive, write_archive, HiddenOrder
from san.hasa.residual_transfer import rounded
from san.hasa.neuron_alignment import match_signatures, response_signatures
from san.hasa.float_primitives import _nll
from benchmarks.neural_graph.train import fit
from benchmarks.aligned_transfer.study import ROOT, DONORS, TARGETS, blocks, sha, store, raw_error

OFFSETS = (0,1000)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def get_models(out,offset):
    original = read(ROOT/"training.json.gz")
    selected = read(out/"targets.json.gz")
    result = {}
    for k in (*DONORS,*TARGETS):
        key = str(k+offset)
        if offset:
            with zipfile.ZipFile(out/"fresh.zip") as z:
                body = z.read(key+".snr")
        else:
            body = (ROOT/(key+".snr")).read_bytes()
            if sha(body)!=original[key]["sha"]:
                raise ValueError("prior checkpoint mismatch")
        if sha(body)!=selected[key]["sha"]:
            raise ValueError("changed checkpoint")
        result[k+offset] = read_archive(body)
    return result


def select(m,val,start):
    x,y = val
    orig = m.logits(x)
    trace = []
    for p in range(start,23):
        v = rounded(m,p)
        pred = v.logits(x)
        error = raw_error(m,v)
        changes = int(np.sum(orig.argmax(1)!=pred.argmax(1)))
        nll = _nll(pred,y)-_nll(orig,y)
        trace.append(dict(precision=p,error=error,changes=changes,delta_nll=nll))
        if error<=.005 and changes==0 and nll<=.001:
            return trace
    raise ArithmeticError("lattice failed validation")


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    data,manifest = blocks()
    if manifest!=json.loads((ROOT/"splits.json").read_text()):
        raise ValueError("unexpected split")
    fit_x = data["donor_train"][0][:384]
    old = read(ROOT/"training.json.gz")
    old_maps = json.loads((ROOT.parents[1]/"aligned_transfer"/"results"/"maps.json").read_text())
    targets = {}
    with zipfile.ZipFile(out/"fresh.zip","w") as archive:
        for offset in OFFSETS:
            for idx in (*DONORS,*TARGETS):
                k = idx+offset
                key = str(k)
                role = "donor" if idx in DONORS else "target"
                if offset:
                    net,history = fit(data[role+"_train"],data[role+"_validation"],k)
                    binary,_ = write_archive(net)
                    archive.writestr(zipfile.ZipInfo(key+".snr"),binary)
                else:
                    binary = (ROOT/(key+".snr")).read_bytes()
                    if sha(binary)!=old[key]["sha"]:
                        raise ValueError("unexpected fit")
                    history = []
                m = read_archive(binary)
                sig = response_signatures(m,fit_x)
                if idx==DONORS[0]:
                    ref = sig
                    perm = HiddenOrder(tuple(np.arange(len(b)) for b in m.biases[:-1]))
                else:
                    perm = match_signatures(ref,sig)
                if not offset and perm.code().hex()!=old_maps[key]["order_hex"]:
                    raise ArithmeticError("alignment changed")
                row = targets[k] = dict(sha=sha(binary),archive_bytes=len(binary),role=role,
                                        history=history,order=perm.code().hex())
                if role=="target":
                    for name,p in (("primary",11),("coarse",9)):
                        row[name] = select(m,data["target_validation"],p)
                print("locked",k,role,flush=True)
    store(out/"targets.json.gz",targets)


if __name__=="__main__":
    run(Path(sys.argv[1]))
