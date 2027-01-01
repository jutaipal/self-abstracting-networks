"""Package the distinct portable data export and its results with stable metadata."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import sys
from hashlib import sha256
folder=Path(sys.argv[1])
paths={'model.py':folder/'model.py','README.md':Path('PORTABLE.md'),'METHODS.md':Path('README.md')}
for name in ['fly','worm','worm_mixed','all','gap']:
    paths[name+'.json.gz']=folder/(name+'.json.gz')
for p in sorted(Path('stats').iterdir()):
    if p.suffix in ['.csv','.json']:
        paths['results/'+p.name]=p
files={k:v.read_bytes() for k,v in paths.items()}
files['SHA256SUMS']=(''.join(f'{sha256(v).hexdigest()}  {k}\n' for k,v in files.items())).encode()
with ZipFile(sys.argv[2],'w') as z:
    for name,b in files.items():
        info=ZipInfo('Connectome-models/'+name,(2027,1,1,0,0,0))
        info.external_attr=0o100644<<16
        z.writestr(info,b,compress_type=ZIP_DEFLATED)
