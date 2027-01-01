"""Wave 0. Ingest aligned instrument blocks, then calibrate a derived view with SC.

Use a checkout of the pinned SAN SIFT revision on PYTHONPATH. Only the
synthetic fixture generator has access to latent detector parameters.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
from san.visionary.semantic_composer import SemanticComposer

SEEDS = (173, 401, 991)
FIT, VALID, TEST = 48, 12, 24
N, W = 3, 256
REF = 128.0


def immutable(x):
    out = np.array(x, dtype="<f8", order="C", copy=True)
    out.flags.writeable = False
    return out


def digest(*xs):
    h = sha256()
    for x in xs:
        h.update(repr((x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Evidence:
    source: tuple
    raw: np.ndarray
    anchors: np.ndarray
    context: np.ndarray
    identities: tuple


def ingest(source, raw, anchors, context):
    """One ingest call for a complete wave of co-observed blocks."""
    raw, anchors, context = map(immutable, (raw, anchors, context))
    if raw.ndim != 3 or anchors.shape != raw.shape[:2]+(2,) or context.shape != raw.shape+(3,):
        raise ValueError("incomplete or misaligned wave")
    if len(source) != len(raw) or len(set(source)) != len(source):
        raise ValueError("ambiguous provenance")
    if not all(np.isfinite(x).all() for x in (raw,anchors,context)):
        raise ValueError("non-finite wave")
    if np.any(anchors[...,1] <= anchors[...,0]):
        raise ValueError("unidentified instrument scale")
    ids = tuple(digest(x,a,z) for x,a,z in zip(raw,anchors,context))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicated evidence")
    return Evidence(tuple(source),raw,anchors,context,ids)


def fixture(seed):
    rng = np.random.default_rng(seed)
    count = FIT+VALID+TEST
    shape = (count,N,W)
    level = rng.integers(28,92,(count,N,1))
    deltas = rng.integers(1,8,shape)
    # Balanced shared and unrelated spectra. No shared spectrum crosses blocks.
    deltas[::2] = deltas[::2,:1]
    deltas[:,:,0] = 0
    truth = level+deltas
    gain = rng.uniform(0.72,1.38,(count,N,1))
    bias = rng.uniform(3,18,(count,N,1))
    # Two traceable standards in the reference context for each instrument.
    anchors = bias+gain*np.array([0.,REF])
    z = rng.uniform(-1,1,shape+(3,))
    drift = 2.6*z[...,0]-1.8*z[...,1]
    observed = bias+gain*(truth+drift+rng.normal(0,0.07,shape))
    labels = tuple(f"{seed}-{i}" for i in range(count))
    return (labels,observed,anchors,z), immutable(truth)


def anchor(x,a):
    return REF*(x-a[...,0,None])/(a[...,1,None]-a[...,0,None])


def calibrate(packet, y_fit, y_valid, seed):
    cut = FIT+VALID
    base = anchor(packet.raw,packet.anchors)
    z = packet.context
    groups = np.repeat(np.arange(FIT),np.prod(z.shape[1:3]))
    # The held-out data never enter either fit. Split SC's internal
    # confirmations by the source block, including all its channels.
    def fit(y):
        return SemanticComposer().compose_numeric(
            z[:FIT].reshape(-1,3),y.ravel(),base_pred=base[:FIT].ravel(),groups=groups,
            feature_names=["context_A","context_B","decoy"],seed=seed,
            max_common_terms=6,max_context_gates=3,max_dormant_recoveries=3)
    def predict(model,sl):
        return model.predict(z[sl].reshape(-1,3),base_pred=base[sl].ravel()).mean.reshape(base[sl].shape)
    model = fit(y_fit)
    valid = slice(FIT,cut)
    gain = np.mean((base[valid]-y_valid)**2)-np.mean((predict(model,valid)-y_valid)**2)
    # Move residuals in whole blocks, preserving within-block correlation.
    null = fit(base[:FIT] + np.roll(y_fit-base[:FIT],1,axis=0))
    held = slice(cut,None)
    sc = predict(model,held)
    views = {"raw":packet.raw[held],"anchor":base[held],
             "wrong_anchor":anchor(packet.raw[held],np.roll(packet.anchors[held],1,axis=0)),
             "permuted":predict(null,held),"sc":sc}
    chosen = "sc" if gain>0 else "anchor"
    return views, chosen, float(gain), model.explain_terms(), null.explain_terms()


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    wave,rows,logs = [],[],[]
    manifest = ["source\tsplit\tsha256\tstandards"]
    raw_dir = out/"raw"
    raw_dir.mkdir(exist_ok=True)
    for seed in SEEDS:
        inputs,truth = fixture(seed)
        t = perf_counter()
        packet = ingest(*inputs)
        ingest_ms = (perf_counter()-t)*1000
        # Content-addressed immutable parent. The physical inputs and
        # reference outputs are separate files. Fitting receives slices.
        for label,values in (("inputs",dict(raw=packet.raw,anchors=packet.anchors,
                                            context=packet.context)),("reference",dict(truth=truth))):
            path = raw_dir/f"{seed}-{label}.npz"
            if not path.exists():
                np.savez_compressed(path,**values)
            with np.load(path,allow_pickle=False) as old:
                assert all(np.array_equal(old[k],v) for k,v in values.items())
        cut = FIT+VALID
        # Negative fixtures must reject duplicates and invalid anchors.
        for part,bad in [(0,packet.source[:1]*len(packet.source)),(2,np.zeros_like(packet.anchors))]:
            broken = list(inputs)
            broken[part] = bad
            try:
                ingest(*broken)
            except ValueError:
                continue
            raise AssertionError("accepted invalid block")
        for i,(label,ident) in enumerate(zip(packet.source,packet.identities)):
            split = "fit" if i<FIT else "validation" if i<cut else "test"
            manifest.append(f"{label}\t{split}\t{ident}\t0,128")
        t = perf_counter()
        views,choice,gain,terms,control = calibrate(packet,truth[:FIT],truth[FIT:cut],seed)
        cal_ms = (perf_counter()-t)*1000
        print(f"seed {seed}, ingest {ingest_ms:.2f} ms, SC with controls {cal_ms:.2f} ms, chosen {choice}")
        assert packet.identities == tuple(digest(x,a,z) for x,a,z in zip(
            packet.raw,packet.anchors,packet.context))
        logs.append(dict(seed=seed,validation_mse_gain=gain,selected=choice,terms=terms,
                         null_terms=control,truth_sha256=digest(truth)))
        for name,view in views.items():
            # Evaluation is the first use of held-out reference values.
            errors = view-truth[cut:]
            rounded = np.rint(view).astype(int)
            if rounded.min()<0 or rounded.max()>255:
                raise ValueError("out of wire range")
            for j,block in enumerate(rounded):
                src = packet.source[cut+j]
                rows.append((src,name,int(name==choice),float(np.mean(errors[j]**2)),
                             float(np.max(np.abs(errors[j]))),int(np.array_equal(block,truth[cut+j]))))
                if name in ("anchor",choice):
                    # One native decision for the entire calibrated 3 x W block.
                    wave.append("\t".join([src+"_"+name,"1"]+[",".join(map(str,r)) for r in block]))
    (out/"manifest.tsv").write_text("\n".join(manifest)+"\n")
    (out/"calibration.json").write_text(json.dumps(logs,indent=2,sort_keys=True)+"\n")
    (out/"calibration.tsv").write_text("source\tview\tselected\tmse\tmax_error\texact_rounded\n"+
        "".join("\t".join(map(str,r))+"\n" for r in rows))
    (out/"blocks.tsv").write_text("\n".join(wave)+"\n")
    for name in sorted(set(r[1] for r in rows)):
        part = [r for r in rows if r[1]==name]
        print(name, "RMSE",float(np.sqrt(np.mean([r[3] for r in part]))),
              "entire blocks rounding exactly",sum(r[-1] for r in part),"/",len(part))


if __name__=="__main__":
    run(Path(sys.argv[1]))
