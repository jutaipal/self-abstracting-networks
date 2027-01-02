"""Fetch original public count matrices. Cache verified byte ranges for restarts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,subprocess,sys
p=Path(sys.argv[1])
p.mkdir(exist_ok=True,parents=True)
files={}
for i,(name,size) in enumerate(zip(['2-1','2-2','2-3','4-1','4-2','6-1','6-2'],
 [34879899,44230953,48368093,60039686,52618841,80449064,92538714])):
    g=6938498+i
    files['Day_'+name+'.h5']=(f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6938nnn/GSM{g}/suppl/GSM{g}_Day_{name}_filtered_feature_bc_matrix.h5',size)
base='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276058/suppl/GSE276058_'
for n,s in [('ms_barcodes.tsv.gz',402364),('ms_features.tsv.gz',5723640),('ms_matrix.mtx.gz',1381702392)]:
    files[n]=(base+n,s)
def get(args):
    path,url,lo,hi,total=args
    if path.exists() and path.stat().st_size==hi-lo+1: return
    tmp=str(path)+'.tmp'
    hdr=str(path)+'.header'
    subprocess.run(['curl','-fsSL','--retry','3','--max-time','150','-D',hdr,'-r',f'{lo}-{hi}',url,'-o',tmp],check=True)
    assert os.stat(tmp).st_size==hi-lo+1 and f'content-range: bytes {lo}-{hi}/{total}' in Path(hdr).read_text().lower()
    os.replace(tmp,path)
with ThreadPoolExecutor(3) as ex:
    for name,(url,size) in files.items():
        if len(sys.argv)>2 and sys.argv[2]=='NE' and not name.startswith('ms_'): continue
        file=p/name
        if file.exists() and file.stat().st_size==size:continue
        bs=20*1024**2
        chunks=[(p/(name+f'.{i}'),url,i,min(i+bs,size)-1,size) for i in range(0,size,bs)]
        list(ex.map(get,chunks))
        with open(file,'wb') as f:
            for path,*_ in chunks:
                f.write(path.read_bytes())
        assert file.stat().st_size==size
        print(name,size,flush=True)
        for path,*_ in chunks:
            path.unlink()
