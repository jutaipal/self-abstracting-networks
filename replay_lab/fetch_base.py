"""Fetch research code from its immutable public GitHub revision and verify before use."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = 'f65bb62c78d3ceab926d1919f3da4ef31269e1b2'
URL = f'https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{REVISION}/ideas/competition/'


def populate(source=None):
    dest = ROOT/'base'
    dest.mkdir(exist_ok=True)
    for name,digest in json.loads((ROOT/'hashes.json').read_text()).items():
        if name=='test_hierarchy.py':
            continue
        path = dest/name
        if path.exists():
            b = path.read_bytes()
        elif source is not None:
            b = (source/name).read_bytes()
        else:
            with urlopen(URL+name, timeout=45) as request:
                b = request.read()
        if hashlib.sha256(b).hexdigest()!=digest:
            raise ValueError(f'Hash mismatch for {name}. Use the pinned revision in a clean folder.')
        if not path.exists():
            path.write_bytes(b)
        print('Verified',name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='Local ideas/competition folder at pinned revision')
    populate(parser.parse_args().source)
