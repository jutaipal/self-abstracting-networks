"""Only needed for the two raw-export checks and third held-out group."""
import hashlib,sys,subprocess,zipfile
from pathlib import Path
from acquire import URL
def acquire(root):
    tmp=root/'additional.ranged.zip'
    with tmp.open('wb') as dest:
        for start,length,sha in [(538474831,42111175,'bba07f2aa3946f16b63242e87db07682411c9193892457e8e886b3a3f5619835'),
                                 (580586006,7795065,'607580481d19638417231759c09e2aac53fe4df6ce7768840945b5c5fbd3a2f4')]:
            f=root/f'{start}.bin'
            if not f.exists():subprocess.run(['curl','--retry','3','-fsSL','--range',f'{start}-{start+length-1}',URL,'-o',str(f)],check=True)
            a=f.read_bytes()
            assert len(a)==length and hashlib.sha256(a).hexdigest()==sha
            dest.seek(start);dest.write(a)
        dest.seek(1656705322);dest.write((root/'end.zip').read_bytes())
    with zipfile.ZipFile(tmp) as z:
        for entry in z.infolist():
            if '..' in Path(entry.filename).parts:continue
            if entry.filename.startswith(('dat/controller_fit_data/example_movie_data/','dat/controller_fit_data/b1_chronic_silence_intersection/')) and entry.filename.endswith('.mat'):
                z.extract(entry,root)
    tmp.unlink()
if __name__=='__main__':acquire(Path(sys.argv[1]))
