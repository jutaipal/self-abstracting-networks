"""Price a complete, separate decoder extension and verify each stored model."""
from pathlib import Path
import json
import struct
import sys
import zipfile
import zlib

from san.hasa import decode_recipient
from benchmarks.residual_transfer.study import compare, rounded
from .prepare import PANELS, models, read, sha, store, exchange, blocks
from .decoder import decode


def run(out):
    raw = Path(__file__).with_name("decoder.py").read_bytes()
    source = zlib.compress(raw,9)
    payload = struct.pack("<I",len(source))+source
    (out/"decoder.bin").write_bytes(payload)
    blob = (out/"decoder.bin").read_bytes()
    if len(blob)!=4+struct.unpack("<I",blob[:4])[0] or zlib.decompress(blob[4:])!=raw:
        raise ArithmeticError("extension byte mismatch")
    targets = read(out/"targets.json.gz")
    cost = json.loads((out/"language_cost.json").read_text())
    checked = {}
    for panel in PANELS:
        scores = read(out/(panel+"_scores.json.gz"))
        x = (exchange() if panel in ("exchanged","random_labels") else blocks())[0]["test"][0]
        left = x.reshape(-1,8,8).copy()
        left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
        left[:,:,-1] = 0
        for k,net in models(out,panel).items():
            row = checked[k] = {}
            with zipfile.ZipFile(out/f"{k}.zip") as z:
                for kind in ("primary","coarse","fine","exact"):
                    b = z.read(kind+".rct")
                    new = decode(b)
                    compare(new,decode_recipient(b))
                    if kind=="exact":
                        compare(new,net)
                    else:
                        compare(new,rounded(net,targets[str(k)][kind][-1]["precision"]))
                    hashes = row[kind] = {}
                    for split,inputs in (("ordinary",x),("left",left.reshape(-1,64))):
                        digest = sha(new.logits(inputs).tobytes())
                        if digest!=scores[str(k)][split][kind]["logit_sha"]:
                            raise ArithmeticError("score drift")
                        hashes[split] = digest
    result = dict(bytes=len(blob),raw=len(raw),sha=sha(blob),programs=sum(map(len,checked.values())),
                  net={k:v["saving"]-len(blob) for k,v in cost["totals"].items()})
    print(result,flush=True)
    store(out/"audit.json.gz",dict(summary=result,verified=checked))


if __name__=="__main__":
    run(Path(sys.argv[1]))
