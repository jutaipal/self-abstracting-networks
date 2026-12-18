from pathlib import Path
import json
import numpy as np
import ctypes as ct

def predict(x,model):
    x=np.require(x,dtype=np.uint8,requirements=['C'])
    assert x.shape[1:]==(80,) and x.max()<4
    p=model['source_model']['pfm_effective']
    widths=np.array(list(map(len,p)),dtype=np.int32)
    log=np.ascontiguousarray(np.log(4*np.vstack(p)),dtype=np.float64)
    b=np.array(model['readout_coeff'],dtype=np.float64)
    assert log.shape==(sum(widths),4) and widths.min()>0 and widths.max()<=80
    assert b.shape==(84+23*len(p),) and model['knots']==list(np.linspace(0,79,5))
    out=np.empty(len(x))
    lib=ct.CDLL(str(Path(__file__).resolve().with_name('predict.so')))
    lib.predict.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4+[ct.c_double,ct.c_void_p]
    lib.predict.restype=None
    lib.predict(len(x),len(p),x.ctypes.data,widths.ctypes.data,log.ctypes.data,
                b.ctypes.data,model['readout_intercept'],out.ctypes.data)
    return out
if __name__=='__main__':
    out=predict(np.load('x.npy'),json.loads(Path('fixed.json').read_text()))
    np.save('pos.npy',out)
