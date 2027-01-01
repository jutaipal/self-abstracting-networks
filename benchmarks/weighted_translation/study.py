"""Run the single-source benchmark, preserving auditable per-model traces."""
from pathlib import Path
from statistics import mean
from time import monotonic
import hashlib
import json
import struct
import sys
import zlib

import numpy as np

from san.hasa import HASAOrchestrator, MissionSpec
from san.hasa.edge_program import read_program, Circuit
from san.hasa.neural_archive import DenseReLU, write_archive
from san.hasa.weighted_translation import WeightedTranslationWorker, translate, _digits
from benchmarks.recipient_transfer.prepare import PANELS, models, blocks, exchange, sha, store, read
from benchmarks.residual_transfer.study import compare
from benchmarks.neural_graph.pilot import rate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "recipient_transfer" / "results"
SCHEDULE = ((1,1), (1,2), (1,2.5), (1,16), (16,1), (1,16), (1,1))
NCONF = 65536
SEED = 981031


def probes(net):
    rng = np.random.default_rng(SEED)
    return tuple((x, net.logits(x)[:,0].copy()) for x in (
        rng.uniform(0, 16, (n, net.weights[0].shape[0])) for n in (16,256,NCONF)))


def dispatch(source, prices, samples, n=NCONF):
    (t,v),(s,w),(c,y) = samples
    worker = WeightedTranslationWorker(source, graph_weight=prices[0], math_weight=prices[1])
    h = HASAOrchestrator(MissionSpec("single-source", "preserve the first logit"),
                         asa_worker=worker, X_train=t, y_train=v, X_screen=s, y_screen=w,
                         X_confirm=c[:n], y_confirm=y[:n])
    report = h.run(max_cycles=1)
    ev, = report.evaluations
    r = worker.result
    if (ev.role != worker.role or report.directives[0].target_worker != worker.role
            or ev.struct_bits_delta != 8*len(r.blob) or sha(r.blob) != ev.provenance["sha256"]):
        raise ArithmeticError("dispatch provenance")
    return r.blob, dict(gate=ev.to_dict(), bytes=len(r.blob), extensions=r.extensions)


def teacher64(net, x):
    y = x.astype(float)/net.divisor
    for i,(a,b) in enumerate(zip(net.weights,net.biases)):
        y = y @ a.astype(float) + b
        if i+1 < len(net.weights):
            y = np.maximum(y,0)
    return y


def inventory(p):
    """Fixed-order prefix count from reconstructed incidence, same partition."""
    result = []
    for layer in p.layers:
        count = fixed = depth = calls = deep_calls = groups = edges = unshared = 0
        for c in layer:
            if not isinstance(c, Circuit):
                raise ArithmeticError("expected only circuits")
            count += len(c.nodes)
            groups += 1
            depths = np.zeros(len(c.nodes)+1, dtype='i')
            for i, (parent, _) in enumerate(c.nodes,1):
                depths[i] = depths[parent]+1
            depth = max(depth,int(depths.max()))
            calls += int(np.count_nonzero(c.refs))
            deep_calls += int(np.count_nonzero(depths[c.refs] >= 3))
            edges += c.refs.size
            ds = _digits(c.coefficients())[1]
            unshared += int(np.count_nonzero(ds))
            keys = np.zeros_like(ds[:,0])
            for digit in ds.transpose(1,0,2):
                keys = 3*keys+digit
                fixed += int(np.count_nonzero(np.bincount(keys[digit != 0])))
        if count > fixed:
            raise ArithmeticError("fixed order dominates optimum")
        result.append(dict(groups=groups, nodes=count, fixed_nodes=fixed, depth=depth,
                           root_slots=edges, nonzero_calls=calls, depth3_calls=deep_calls,
                           unfactored_signed_edges=unshared))
    return result


def inspect(net, stream, x, y):
    p = read_program(stream)
    fresh = p.dense()
    compare(net,fresh)
    total = sum((len(w)+1)*len(b) for w,b in zip(net.weights,net.biases))
    n = sum(a.size for layer in p.layers for a in layer if not isinstance(a, Circuit))
    score = dict(graph_cells=total-n, math_cells=n)
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    for name,values in (("ordinary",x),("left",left.reshape(-1,64))):
        z = net.logits(values)
        if z.tobytes() != fresh.logits(values).tobytes():
            raise ArithmeticError("original float32 logits changed")
        direct = p.logits(values)
        independent = teacher64(net,values)
        diff = float(abs(direct-independent).max())
        if diff > 1.e-10:
            raise ArithmeticError("independent circuit replay mismatch")
        flips = np.flatnonzero(direct.argmax(1) != z.argmax(1))
        score[name] = dict(n=len(y), changed=flips.tolist(), max_vs_float64=diff,
                           max_vs_float32=float(abs(direct-z).max()), dense=rate(y,z),
                           direct=rate(y,direct), direct_sha=sha(direct.tobytes()),
                           dense_sha=sha(z.tobytes()))
    return score


def run_one(out, panel, seed, net, test):
    samples = probes(net)
    archive, sizes = write_archive(net)
    source = net
    row = dict(panel=panel, seed=seed, archive_bytes=len(archive), archive_sha=sha(archive),
               archive_method=sizes["method"], steps=[], replay={})
    # The labels and test images are unavailable to the worker. Run all
    # stages before any task scores. The only input program is source.
    streams = []
    for pair in SCHEDULE:
        source, info = dispatch(source,pair,samples)
        streams.append(source)
        row["steps"].append(info)
    if not streams[0] == streams[4] == streams[6] or streams[3] != streams[5]:
        raise ArithmeticError("pressure hysteresis")
    if translate(net, math_weight=16).blob != streams[3] or translate(streams[0]).blob != streams[0]:
        raise ArithmeticError("cold or unchanged control differs")
    short, row["short"] = dispatch(net,(1,16),samples,256)
    if short != streams[3]:
        raise ArithmeticError("audit sample count affected translation")
    row["inventory"] = inventory(read_program(streams[3]))
    for i in range(4):
        row["replay"][str(i)] = inspect(net,streams[i],*test)
    if seed == PANELS["original"][0]:
        for i in range(4):
            (out/f"stage{i}.bin").write_bytes(streams[i])
    return row


def run(out, single=False):
    out.mkdir(parents=True,exist_ok=True)
    tic = monotonic()
    for panel in PANELS:
        data = blocks() if panel in ("original","repeat") else exchange()
        for seed,net in models(BASE,panel).items():
            row = run_one(out,panel,seed,net,data[0]["test"])
            store(out/f"{seed}.json.gz",row)
            print(panel, seed, [v["bytes"] for v in row["steps"]],
                  sum(v["gate"]["accepted"] for v in row["steps"]),round(monotonic()-tic,2),flush=True)
            if single:
                return


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--one" in sys.argv)
