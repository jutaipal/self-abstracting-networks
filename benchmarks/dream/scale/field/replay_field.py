"""Replay the primary and both tangent variants from the frozen parameters."""
import numpy as np
from features import extract
from refresh import predict_update
from fit_field import predict
from gate import infer,slope

def replay(x):
    a=extract(x)
    f=a[:,0]
    u=predict_update(x,np.load('update.npz'))
    c=np.load('heads.npz')['calibrate']
    t=infer(a,c,np.load('gates.npz')['tangent'],'tangent')
    q=np.load('modes.npz')
    z=(a[:,151:]-q['mu'])@q['W'][:,:9]
    correction=predict(a,'additive',q['linear'])+((z*z-1)@q['val'][:9])
    return {'rank9_refresh':f+correction+u,
            'tangent_refresh':f+t+u,
            'tangent_sensitive':f+t+slope(f,c)*u}

if __name__=='__main__':
    p=replay(np.load('scaled.npz')['xt'])
    np.testing.assert_allclose(p['rank9_refresh'],np.load('field_primary.npy'),rtol=0,atol=1e-10)
    np.savez('challenge_outputs.npz',**p)
    print('PASS compact rank-nine replay')
