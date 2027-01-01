"""Byte ranges of the public Whitehead et al. 2022 data. No study code runs."""
import hashlib,json,sys,zipfile,subprocess
from pathlib import Path
URL='https://ecommons.cornell.edu/bitstreams/9ceb2b19-3a3f-4e95-b364-6abb73a6c52c/download'
def fetch(root):
    root.mkdir(parents=True,exist_ok=True)
    ranges=json.loads(Path('ranges.json').read_text())
    temp=root/'cornell.ranged.zip'
    with temp.open('wb') as out:
        for name,(start,n,digest) in ranges.items():
            f=root/name
            if not f.exists():
                subprocess.run(['curl','--retry','3','-fsSL','--range',f'{start}-{start+n-1}','--max-filesize',str(n),URL,'-o',str(f)],check=True)
            raw=f.read_bytes()
            assert len(raw)==n and hashlib.sha256(raw).hexdigest()==digest,name
            out.seek(start);out.write(raw)
    with zipfile.ZipFile(temp) as data:
        for entry in data.infolist():
            path=entry.filename
            if not path.startswith('dat/') or '..' in Path(path).parts:continue
            if (path.startswith('dat/controller_fit_data/combined') or
              (path.startswith('dat/opto_data/') and path.endswith(('accelStruct.mat','wingKinPhaseGrandMeanStruct.mat'))) or
              path.startswith('dat/muscle_imaging/normalized_data/fixation_initiation')) and path.endswith('.mat'):
                data.extract(entry,root)
    temp.unlink()
if __name__=='__main__':fetch(Path(sys.argv[1]))
