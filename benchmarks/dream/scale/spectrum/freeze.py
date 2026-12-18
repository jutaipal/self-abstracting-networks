"""Freeze validation-stage scores and model choices. No test truth."""
from pathlib import Path
import hashlib
import numpy as np
s=slice(300000,320000)
y=np.load('y.npy')[s]
for name in ['short','pos','full','flat','adapted','correction','residual','resnoparity','position_slope','tilt','gradient','no_parity']:
    a=np.load(name+'.npy')[s]
    if name in ['correction','residual','resnoparity','position_slope']:
        a=a+np.load('pos.npy')[s]
    if name=='position_slope':a+=np.load('residual.npy')[s]
    if name=='tilt':a+=np.load('full.npy')[s]
    if name=='gradient':a+=np.load('adapted.npy')[s]
    print(name,round(float(np.mean((y-a)**2)),7),hashlib.sha256(a.tobytes()).hexdigest())
