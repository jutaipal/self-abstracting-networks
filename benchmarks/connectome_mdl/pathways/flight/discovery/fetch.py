"""Pin original flight and tethered-flight files. No downloaded code executes."""
import sys,hashlib
from pathlib import Path
from urllib.request import urlopen
A='TuragaLab/FlySuite/f2f2f11435c5f9f95ac2a73cad4e0bd84b06d8a7/data/'
B='samcwhitehead/dorsal_vnc_analysis/f42736bfb2857f2f42fa170b8fe74574ba367bcb/'
FILES={
'fly.h5':(A+'flight-dataset_saccade-evasion_augmented.hdf5','64f2cb39cf1a938435f1876267935710aa931a5d3887fedee37c98073ca50426'),
'kf.mat':(B+'flight/data/kf_data_struct.mat','ec0cdee209cbeeee6adf674055768c4c934129421bf3c4895e83f9c25a1ab5f9'),
'drivers.xlsx':(B+'anatomy/data/driver_line_list.xlsx','3324de680d904ca6cae7d5caa3751bfbf7c61063fe74fe67c22e67f6337fcaa5')}
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
    for name,(path,sha) in FILES.items():
        p=dest/name
        if p.exists():data=p.read_bytes()
        else:
            with urlopen('https://raw.githubusercontent.com/'+path,timeout=180) as response:data=response.read()
        assert hashlib.sha256(data).hexdigest()==sha
        if not p.exists():p.write_bytes(data)
        print(name,len(data))
