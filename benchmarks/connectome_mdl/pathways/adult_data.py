"""Acquire unmodified study supplements at one pinned revision."""
from routes import files
from pathlib import Path
from urllib.request import urlopen
import hashlib,sys
BASE='https://raw.githubusercontent.com/flyconnectome/2025malecns/2cee740c1e6e558df46875d2ca8e46fb0d03d297/supplemental_data/'
names={'bridge.csv':'dnan_cluster_function_20260509.csv','columns.xlsx':'optic-column-type-assignments-v1.0.xlsx',
       'flow.tar.gz':'maxflow_sensorimotor_edges.20260509T1103.parquet.tar.gz'}
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
    for file,path in names.items():
        p=root/file
        if p.exists():data=p.read_bytes()
        else:
            with urlopen(BASE+path,timeout=180) as stream:data=stream.read()
        if hashlib.sha256(data).hexdigest()!=files[file]:raise ValueError(file)
        if not p.exists():p.write_bytes(data)
        print(file,len(data))
