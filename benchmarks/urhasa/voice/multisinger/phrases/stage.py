"""Stage verified, unmodified local inputs without network access or redistribution."""
from pathlib import Path
from hashlib import sha1
import json
import sys


def run(mirrors,dest):
    here=Path(__file__).resolve().parent
    entries=[]
    for src,target in [(here.parent/'identity'/'recordings.json','base'),
                       (here/'inputs.json','extra'),(here/'xi.json','extra')]:
        for r in json.loads(src.read_text()):
            path=mirrors/r['repo']/r['path']
            dst=dest/target/r.get('file',r.get('local'))
            if not path.is_file() or dst.exists():
                raise ValueError('missing input or existing destination '+str(path))
            x=path.read_bytes()
            if sha1(f'blob {len(x)}\0'.encode()+x).hexdigest()!=r['sha']:
                raise ValueError('unexpected blob '+str(path))
            entries.append((path,dst))
    dest.mkdir()
    for folder in ('base','extra'):
        (dest/folder).mkdir()
    for path,dst in entries:
        dst.symlink_to(path.resolve())
    print(len(entries),'verified local inputs')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
