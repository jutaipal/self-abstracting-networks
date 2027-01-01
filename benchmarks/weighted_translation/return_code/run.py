"""Keep a donor-derived book, then test graph and direct routes on identical inputs."""
from pathlib import Path
import json
import struct
import sys
import zlib

import numpy as np
from san.hasa import prefix_reader
from san.hasa.neural_archive import write_archive
from san.hasa.prefix_return import Book, fit, encode_collection, graph_record, direct_record
from san.hasa.prefix_reader import decode_collection
from benchmarks.recipient_transfer.prepare import PANELS, models, sha, blocks, exchange, read, store
from benchmarks.residual_transfer.prepare import DONORS
from benchmarks.residual_transfer.study import compare
from benchmarks.recipient_transfer.prepare import get_models, PREVIOUS
from ..study import BASE, HERE, probes, dispatch

LEVELS = range(5)
DRAWS = range(63001,63100)


def record(model):
    blob,info = dispatch(model,(1,16),probes(model))
    if not info["gate"]["accepted"]:
        raise AssertionError("confirmation failed")
    r = graph_record(blob)
    direct = direct_record(model)
    np.testing.assert_array_equal(r.words,direct.words)
    return r, direct, info


def price(models,book):
    # Independent length oracle for permutations, including byte rounding.
    width,_ = book.table()
    total = len(book.header(len(models)))
    for r in models:
        lengths = width[r.heads(book.b)]
        misses = int((lengths==0).sum())
        bits = int(lengths.sum())+int(width[65535])*misses
        total += 9 + 2*len(r.widths) + (bits+7)//8
        total += ((8+book.b)*misses+7)//8 + ((24-book.b)*len(r.words)+7)//8
    return total


def select(donors):
    rows = []
    for b in LEVELS:
        bodies,headers = [],[]
        for i,d in enumerate(donors):
            book = fit(donors[:i]+donors[i+1:],b)
            h = len(book.header(1))
            bodies.append(len(encode_collection([d],book))-h)
            headers.append(h)
        rows.append(dict(depth=b,held_out=bodies,headers=headers,
                         score=sum(bodies)+sum(headers)/len(headers)))
    winner = min(rows,key=lambda r:r["score"])
    return fit(donors,winner["depth"]),rows


def shuffled(book,seed):
    # Keep the exponent, code length histogram, unseen-pattern escape,
    # topology, and dictionary size. Reassign the refined patterns only.
    rng = np.random.default_rng(seed)
    keys = np.asarray([k for k,_ in book.entries])
    changed = keys.copy()
    for p in np.unique(keys >> book.b):
        idx = np.flatnonzero((keys >> book.b)==p)
        changed[idx] = rng.permutation(keys[idx])
    return Book(book.b,tuple((int(k),d) for k,(_,d) in zip(changed,book.entries)))


def verify(blob,originals):
    decoded = decode_collection(blob)
    if len(decoded) != len(originals):
        raise AssertionError("network count")
    for m,n in zip(originals,decoded):
        compare(m,n)
    return decoded


def audit(group,book,donors,reader_bytes):
    records = [r["graph"] for r in group]
    originals = [r["net"] for r in group]
    stream = encode_collection(records,book)
    verify(stream,originals)
    if (len(stream) != price(records,book)
            or encode_collection([r["direct"] for r in group],book)!=stream):
        raise AssertionError("matched direct route or length check failed")
    spectrum,pooled,local = [],[],[]
    for b in LEVELS:
        frozen = encode_collection(records,fit(donors,b))
        pool = encode_collection(records,fit(records,b))
        verify(frozen,originals)
        verify(pool,originals)
        spectrum.append(len(frozen))
        pooled.append(len(pool))
    for r,n in zip(records,originals):
        options = []
        for b in LEVELS:
            v = encode_collection([r],fit([r],b))
            verify(v,[n])
            options.append(len(v))
        local.append(options)
    nulls = []
    for seed in DRAWS:
        alt = shuffled(book,seed)
        cost = price(records,alt)
        if seed in (DRAWS.start,DRAWS.stop-1):
            trial = encode_collection(records,alt)
            verify(trial,originals)
            if cost!=len(trial):
                raise AssertionError("shuffled length oracle mismatch")
        nulls.append(cost)
    p = (1+sum(x<=len(stream) for x in nulls))/(1+len(nulls))
    baseline = sum(r["archive"] for r in group)
    return dict(n=len(group),seeds=[r["seed"] for r in group],snr1=baseline,
                frozen_spectrum=spectrum,pooled_spectrum=pooled,local_spectra=local,
                local=sum(map(min,local)),pooled=min(pooled),
                payload=len(stream),header=len(book.header(len(group))),
                with_reader=len(stream)+reader_bytes,sha=sha(stream),
                saving=baseline-len(stream)-reader_bytes,
                direct_same_bytes=True,permuted=nulls,p=p)


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    raw = Path(prefix_reader.__file__).read_bytes()
    compressed = zlib.compress(raw,9)
    payload = struct.pack("<I",len(compressed))+compressed
    (out/"decoder.bin").write_bytes(payload)
    if zlib.decompress(payload[4:]) != raw:
        raise AssertionError("decoder bytes")
    source = get_models(PREVIOUS,0)
    donors,directs,trace = [],[],{}
    for seed in DONORS:
        r,d,info = record(source[seed])
        donors.append(r)
        directs.append(d)
        trace[seed] = info
    book,cv = select(donors)
    if (book,cv) != select(directs):
        raise AssertionError("direct donors disagree")
    freeze = dict(donors=trace,cv=cv,level=book.b,entries=book.entries)
    store(out/"frozen.json.gz",freeze)
    print("frozen",book.b,[x["score"] for x in cv],flush=True)
    groups,checks = {},{}
    for panel in PANELS:
        group = groups[panel] = []
        for seed,model in models(BASE,panel).items():
            old = read(HERE/"results"/f"{seed}.json.gz")
            r,d,info = record(model)
            archive,_ = write_archive(model)
            if (info["gate"]["provenance"]["sha256"] != old["steps"][3]["gate"]["provenance"]["sha256"]
                    or sha(archive)!=old["archive_sha"]):
                raise AssertionError("source disagreement")
            group.append(dict(seed=seed,graph=r,direct=d,net=model,archive=len(archive)))
            checks[seed] = dict(gate=info,source_sha=sha(archive))
        stream = encode_collection([r["graph"] for r in group],book)
        decoded = verify(stream,[r["net"] for r in group])
        (out/(panel+".bin")).write_bytes(stream)
        x = (blocks() if panel in ("original","repeat") else exchange())[0]["test"][0]
        shifted = np.zeros_like(x).reshape(-1,8,8)
        shifted[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
        for r,n in zip(group,decoded):
            for tag,values in (("ordinary",x),("left",shifted.reshape(-1,64))):
                a,b = r["net"].logits(values),n.logits(values)
                if a.tobytes()!=b.tobytes():
                    raise AssertionError("prediction drift")
                checks[r["seed"]][tag] = dict(rows=len(values),sha=sha(a.tobytes()))
        print(panel,len(stream),flush=True)
    groups["trained"] = groups["original"]+groups["repeat"]+groups["exchanged"]
    results = {k:audit(group,book,donors,len(payload)) for k,group in groups.items()}
    summary = dict(groups=results,level=book.b,decoder_bytes=len(payload),
                   decoder_sha=sha(payload),draws=list(DRAWS),cv=cv)
    store(out/"checks.json.gz",checks)
    (out/"summary.json").write_text(json.dumps(summary,allow_nan=False,sort_keys=True,indent=2)+"\n")
    print({k:v for k,v in results["trained"].items() if not isinstance(v,list)},flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
