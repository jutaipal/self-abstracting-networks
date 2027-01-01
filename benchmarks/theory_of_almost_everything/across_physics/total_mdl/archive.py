"""Package all 44 raw packets and preserve two small examples for direct decoding."""
import gzip
import json
from pathlib import Path

root = Path("results")
files = {p.name:p.read_bytes().hex() for p in sorted((root/"packets").glob("*.bin"))}
assert len(files)==44
bundle = gzip.compress(json.dumps(files,sort_keys=True).encode("ascii"),mtime=0)
assert json.loads(gzip.decompress(bundle))==files
(root/"packets.json.gz").write_bytes(bundle)
for method,name in (("hasa+","joint"),("hasaPacked+","packed")):
    (root/(name+".bin")).write_bytes(bytes.fromhex(files[method+"_joint_0.1_0_0_0.bin"]))
