"""Minimal HDF5 reader for the pinned flight trajectory archive on Linux."""
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
import hashlib
import numpy as np
import sys
from collections import Counter
def raw(folder):
    p=folder/'fly.h5'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='64f2cb39cf1a938435f1876267935710aa931a5d3887fedee37c98073ca50426'
    lib=ct.CDLL(find_library('hdf5_serial') or find_library('hdf5'))
    i,s,z,b=ct.c_longlong,ct.c_char_p,ct.c_int,ct.c_void_p
    def call(fn,out,types,*a):
        f=getattr(lib,fn);f.argtypes=types;f.restype=out
        v=f(*a)
        if v<0:raise ValueError(fn)
        return v
    h=call('H5Fopen',i,[s,z,i],str(p).encode(),0,0)
    def members(group):
        g=call('H5Gopen2',i,[i,s,i],h,group.encode(),0)
        n=ct.c_ulonglong()
        call('H5Gget_num_objs',z,[i,b],g,ct.byref(n))
        ans=[]
        for j in range(n.value):
            buf=ct.create_string_buffer(1024)
            call('H5Gget_objname_by_idx',i,[i,i,b,i],g,j,buf,1024);ans.append(buf.value.decode())
        call('H5Gclose',z,[i],g)
        return ans
    def read(key):
        d=call('H5Dopen2',i,[i,s,i],h,key.encode(),0)
        ty=call('H5Dget_type',i,[i],d);sp=call('H5Dget_space',i,[i],d)
        shape=np.zeros(4,np.int64)
        assert call('H5Sget_simple_extent_ndims',z,[i],sp)<=4
        dim=call('H5Sget_simple_extent_dims',z,[i,b,b],sp,shape.ctypes.data,None)
        size=call('H5Tget_size',i,[i],ty);kind=call('H5Tget_class',z,[i],ty)
        if kind==3:
            var=call('H5Tis_variable_str',z,[i],ty)
            char=s() if var else ct.create_string_buffer(size+1)
            call('H5Dread',z,[i,i,i,i,i,b],d,ty,0,0,0,ct.byref(char))
            val=char.value.decode()
            if var:call('H5free_memory',z,[b],char)
        else:
            assert kind in (1,0)
            val=np.empty(tuple(shape[:dim]),dtype=('<f' if kind else '<i')+str(size))
            call('H5Dread',z,[i,i,i,i,i,b],d,ty,0,0,0,val.ctypes.data)
            val=val.astype(float)
        for mode,j in [('D',d),('T',ty),('S',sp)]:call('H5'+mode+'close',z,[i],j)
        return val
    try:
        keys=members('trajectories')
        dt=float(read('timestep_seconds'))
        if __name__=='__main__':print(members('/'),members('trajectories/'+keys[0]),dt,len(keys))
        return dt,[(key,*(read('trajectories/'+key+'/'+name) for name in ['trajectory_type','com_qpos','com_qvel'])) for key in keys]
    finally:call('H5Fclose',z,[i],h)
if __name__=='__main__':
    dt,records=raw(Path(sys.argv[1]))
    print(Counter(t for _,t,_,_ in records))
    for k,t,q,v in records[::68]:
        print(k,t,q.shape,q[0],v[0],np.round((q[-1]-q[0])[:3],3))
    print(np.percentile([len(q) for k,t,q,v in records],[0,5,50,95,100]))
