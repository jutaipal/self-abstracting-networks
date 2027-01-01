"""Fetch and checksum the two original files. No code imported from data repos."""
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen

FILES={
 'funatlas.h5':('francescorandi/wormneuroatlas/b2e13d88b670efcb3438aeacba2ad4bd6c383933/wormneuroatlas/data/funatlas.h5',
                '53a99055667b853e1d3d6be573ec2613d38c9f6989f302ec38ecd38dd50c7975'),
 'raw_data.mat':('samuellab/Larval-ORN/1618850795214b9d1649caccc5ab96fbc9ada7ba/Figure5/data/raw_data.mat',
                 '180538f93c8928a838cd41fed65a24be62dda04acd669d4969446414cb2b1642')}
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
    for key,(part,expected) in FILES.items():
        p=dest/key
        if p.exists():data=p.read_bytes()
        else:
            with urlopen('https://raw.githubusercontent.com/'+part,timeout=120) as stream:
                data=stream.read()
        if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Unexpected bytes in '+key)
        if not p.exists():p.write_bytes(data)
        print(key,len(data),expected)
