"""NumPy-only evaluation in the extracted model bundle. Signals have arbitrary units."""
import numpy as np
from pathlib import Path
ROOT=Path(__file__).parent
def visual(domain='ml',method='full'):
    """Returns visual IDs, motor IDs, a function accepting an input vector."""
    name={'full':domain,'two':'middle10','guarded':'guarded'}[method]
    if method!='full' and domain!='ml':raise ValueError('Reduced factors are for middle leg')
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as arrays:
        values=dict(arrays)
    def apply(x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(len(values['src']),):raise ValueError('expected one amplitude per source')
        if method=='full':return values['T']@x
        y=values['left']@(values['right']@x)
        if method=='guarded':y+=values['residual']@x[values['ix']]
        return y
    return values['src'],values['dst'],apply
def larval():
    """Returns visual IDs, DN-VNC IDs, a function accepting a time by visual array."""
    with np.load(ROOT/'larva10.npz',allow_pickle=False) as arrays:
        U,M,V=arrays['U'],arrays['M'],arrays['V']
        inputs,outputs=arrays['src'],arrays['dst']
    def apply(x):
        q=np.asarray(x)@V
        if q.ndim!=2:raise ValueError('expected time x visual array')
        y=np.zeros((len(q)+len(M),U.shape[1]))
        for j,block in enumerate(M,1):y[j:j+len(q)]+=q@block.T
        return y@U.T
    return inputs,outputs,apply
if __name__=='__main__':
    for method in ['full','two','guarded']:
        src,dst,fn=visual('ml',method)
        y=[float(fn(src==i)[dst==805010].item()) for i in (150634,135626)]
        print(method,y,'percent difference',100*(y[1]/y[0]-1))
    src,dst,fn=larval()
    print('larva',len(src),'inputs',len(dst),'outputs, one impulse plus runout',fn(np.ones((1,len(src)))).shape)
