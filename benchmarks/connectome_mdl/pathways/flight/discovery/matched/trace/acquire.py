"""Retrieve public archives with checksums. Never execute third-party code or unpickle data."""
from pathlib import Path
from extract import check
import subprocess,sys
BUCKET='https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/'
CAL='https://data.caltech.edu/api/records/j5ncb-76c22/files/'
files={'body-ann.feather':(BUCKET+'body-annotations-male-cns-v0.9-minconf-0.5.feather','f48c3143f0e8920fa1b4799c9ae51c8c'),
       'weights.feather':(BUCKET+'connectome-weights-male-cns-v0.9-minconf-0.5.feather','041906b37b2c3f51267547a7c6d5cca7')}
for name,digest in [('connectomics','1d77943d8f6124bcdc1b1cc9e0d8154b'),('2p','e87f147b85bb860c5a37312ffcf79fc7'),('free_flight','2fcd8104007d4f6d1e0a5cb103ca2ce7')]:
    files[name+'.zip']=(CAL+name+'.zip/content',digest)
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
    for target,(url,digest) in files.items():
        p=root/target
        if not p.exists():
            tmp=p.with_suffix(p.suffix+'.part')
            subprocess.run(['nohup','curl','-fsSL','--retry','2',url,'-o',str(tmp)],check=True)
            check(tmp,digest);tmp.rename(p)
        check(p,digest);print(target,digest,flush=True)
