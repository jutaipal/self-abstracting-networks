"""Read the Si et al. v7.3 time courses via HDF5. Only pinned data are decoded."""
from pathlib import Path
import numpy as np
import ctypes as c
from ctypes.util import find_library
import hashlib
import pandas as pd

def load_fly(folder):
    path=folder/'raw_data.mat'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='180538f93c8928a838cd41fed65a24be62dda04acd669d4969446414cb2b1642'
    lib=c.CDLL(find_library('hdf5_serial') or find_library('hdf5'))
    i,s,z,p=c.c_longlong,c.c_char_p,c.c_int,c.c_void_p
    def call(fn,out,types,*a):
        f=getattr(lib,fn);f.argtypes=types;f.restype=out
        v=f(*a)
        if v<0:raise ValueError(fn)
        return v
    file=call('H5Fopen',i,[s,z,i],str(path).encode(),0,0)
    def read(ds):
        if isinstance(ds,str):ds=call('H5Dopen2',i,[i,s,i],file,ds.encode(),0)
        dtype=call('H5Dget_type',i,[i],ds)
        space=call('H5Dget_space',i,[i],ds)
        n=call('H5Sget_simple_extent_npoints',i,[i],space)
        assert n<=1000000
        cls=call('H5Tget_class',z,[i],dtype)
        size=call('H5Tget_size',c.c_size_t,[i],dtype)
        raw=np.empty(n,dtype={1:'<f',0:'<u',7:'<u'}[cls]+str(size))
        call('H5Dread',z,[i,i,i,i,i,p],ds,dtype,0,0,0,raw.ctypes.data)
        if cls==7:
            assert size==8
            val=[read(call('H5Rdereference2',i,[i,i,z,p],ds,0,0,raw.ctypes.data+k*8)) for k in range(n)]
        elif cls==0 and size==2:val=raw.tobytes().decode('utf-16-le')
        else:val=raw.item() if len(raw)==1 else raw
        for key,handle in [('D',ds),('T',dtype),('S',space)]:call('H5'+key+'close',z,[i],handle)
        return val
    tables=[];stim={}
    for name in ['mseq_exp','inverse_mseq_exp']:
        stim[name]=tuple(read(name+'/stimuli_'+j) for j in ['t','s'])
        t=pd.DataFrame({k:read(name+'/ORN_data/'+k) for k in ['animal_id','exp_id','ORN','odor','concentration','s','t']})
        t['stim']=name;tables.append(t)
    call('H5Fclose',z,[i],file)
    return pd.concat(tables,ignore_index=True),stim
