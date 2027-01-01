"""Acquire pinned public observations and the pinned H-ASA modules. No source is executed."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

for repo,sha,path,dest,digest in json.loads(Path("sources.json").read_text()):
    out = Path(dest)
    if out.exists():
        data = out.read_bytes()
    else:
        with urlopen(f"https://raw.githubusercontent.com/{repo}/{sha}/{path}",timeout=60) as r:
            data = r.read()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(f"unexpected bytes for {path}")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    print(dest, len(data))
