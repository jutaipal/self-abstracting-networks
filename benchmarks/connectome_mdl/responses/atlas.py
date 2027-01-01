"""Read four published HDF5 arrays. Prefer h5py, or the same library's C ABI."""
import numpy as np

def load_atlas(path):
    try:
        import h5py
    except ModuleNotFoundError as e:
        if e.name!='h5py':raise
        return read_c(path)
    with h5py.File(path,'r') as f:
        return tuple(f[k][:] for k in ('neuron_ids','wt/dFF','wt/dFF_all','wt/q'))

def read_c(path):
    import ctypes as c
    from ctypes.util import find_library
    lib=c.CDLL(find_library('hdf5_serial') or find_library('hdf5'))
    i,s,z,p=c.c_longlong,c.c_char_p,c.c_int,c.c_void_p
    def call(fn,out,types,*args):
        f=getattr(lib,fn);f.argtypes=types;f.restype=out
        v=f(*args)
        if v<0:raise ValueError(fn)
        return v
    file=call('H5Fopen',i,[s,z,i],str(path).encode(),0,0)
    def read(name,typ,cls):
        ds=call('H5Dopen2',i,[i,s,i],file,name.encode(),0)
        dtype=call('H5Dget_type',i,[i],ds)
        space=call('H5Dget_space',i,[i],ds)
        dim=(i*32)()
        nd=call('H5Sget_simple_extent_dims',z,[i,c.POINTER(i),c.POINTER(i)],space,dim,None)
        size=call('H5Tget_size',c.c_size_t,[i],dtype)
        assert call('H5Tget_class',z,[i],dtype)==cls and size==np.dtype(typ).itemsize
        raw=np.empty(dim[:nd],typ)
        if cls==9:
            base=call('H5Tget_super',i,[i],dtype)
            assert call('H5Tget_size',c.c_size_t,[i],base)==8 and call('H5Tget_class',z,[i],base)==1
            call('H5Tclose',z,[i],base)
        call('H5Dread',z,[i,i,i,i,i,p],ds,dtype,0,0,0,raw.ctypes.data)
        if cls==9:
            v=np.empty(raw.shape,dtype=object)
            for k,(n,addr) in enumerate(raw.reshape(-1)):
                v.flat[k]=np.frombuffer(c.string_at(int(addr),int(n)*8),'<f8') if n else np.empty(0)
            call('H5Treclaim',z,[i,i,i,p],dtype,space,0,raw.ctypes.data)
        else:v=raw
        for key,handle in [('D',ds),('T',dtype),('S',space)]:call('H5'+key+'close',z,[i],handle)
        return v
    arrays=read('neuron_ids','S5',3),read('wt/dFF','<f8',1),read('wt/dFF_all',[('n','uintp'),('addr','uintp')],9),read('wt/q','<f8',1)
    call('H5Fclose',z,[i],file)
    return arrays
