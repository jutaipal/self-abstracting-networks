"""Isolate previous calibration sites from the additional locations."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from design import read,save


def runs(file):
    assert hashlib.md5(file.read_bytes()).hexdigest()=='1a2124c61db8b44110c2c8bd7fa88342'
    raw = np.loadtxt(file,skiprows=1,delimiter=',',encoding='utf-8-sig')
    assert raw.shape==(9,8) and len(set(map(tuple,raw[:,:2])))==9
    assert np.all(raw[:,3::2]>0)
    return raw


def mask(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    data = runs(src/'Fig2.csv')
    prior = np.isin(np.round(data[:,0],2),(.04,.09))
    assert sum(prior)==5 and all(data[~prior,0]<0)
    assert set(data[prior,0]).isdisjoint(data[~prior,0])
    save(dest/'settings.json',dict(phase_positions_m=np.unique(data[:,0]),
         calibration=data[prior],clock=[{k:r[k] for k in ['id','survey','survey_sd','clock_sd','unit']}
                                         for r in read(src/'clocks.csv')],
         legacy=np.loadtxt(src/'legacy.tsv',delimiter='\t',skiprows=6,usecols=(3,5))))
    print('Four test positions withheld jointly. Clock outcomes removed.')


if __name__=='__main__':
    mask(*map(Path,sys.argv[1:]))
