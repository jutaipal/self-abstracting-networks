"""Strictly past inputs. Each temporal region warms up independently."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(os.environ.get("DATA","radiation"))
EVENTS = {"pitch":"Pechblende.csv","balloon":"Radon.csv"}
COUNTS = {"cs1":"137cs_1ms.csv","cs10":"137cs_10ms.csv"}
TASKS = ("pitch","balloon","cs1","cs10","room10","room60")
FIELDS = ("temperature","humidity","pressure","tvoc","ventilation")


def ordered(name):
    if name in EVENTS:
        x = np.loadtxt(DATA/EVENTS[name],delimiter=",",skiprows=1)
        assert np.all(np.diff(x[:,0])==1) and np.all(np.diff(x[:,1])>0)
        return np.diff(x[:,1]), x[:-1,1], x[:-1,2:]
    v = np.loadtxt(DATA/COUNTS[name],delimiter=",",skiprows=1)
    return v,None,None


def blocks(name):
    if name.startswith("room"):
        data = pd.read_csv(DATA/"room.csv")
        assert data.time.is_monotonic_increasing and data.time.is_unique
        assert (data.state_time<=data.time).all() and data.sensor_id.nunique()==1
        assert set(data.state)=={"On","Off"} and not data.isna().any().any()
        data["ventilation"] = (data.state=="On").astype(float)
        data = data[["time","radon",*FIELDS]].to_numpy(float)
        n = len(data)
        def part(a,b):
            return room(data[a:b],1 if name=="room10" else 6)
    else:
        val,time,mark = ordered(name)
        n = len(val)
        def part(a,b):
            # Drop the shared boundary pulse even before reserving lag history.
            return series(val[a+1:b],a+1,None if time is None else time[a+1:b],
                          None if mark is None else mark[a+1:b])
    stops = [int(n*q) for q in (0,.4,.55,.7,1)]
    return [part(a,b) for a,b in zip(stops,stops[1:])]


def periodic(t,periods):
    phase = 2*np.pi*t[:,None]/np.array(periods)
    return np.column_stack([np.cos(phase),np.sin(phase)])


def series(raw,start,t,mark):
    y = np.log(raw) if t is not None else raw
    i = np.arange(64,len(y))
    lag = np.column_stack([y[i-j] for j in (1,2,3,4,8,16,32,64)])
    sums = np.r_[0.,np.cumsum(y)]
    roll = np.column_stack([(sums[i]-sums[i-j])/j for j in (4,16,64)])
    hist = np.column_stack([lag,roll])
    clock = (periodic(t[i],(.01,.02,.1,1,10,60,600)) if t is not None else
             periodic(i+start,(2,3,4,5,8,10,16,32,60,100)))
    local = np.column_stack([lag[:,:4]**2,lag[:,0]*lag[:,1],roll[:,0]-roll[:,-1]])
    if mark is None:
        aux = np.column_stack([y[i-j] for j in (5,6,7,9,10,12)])
        state = np.column_stack([y[i-j] for j in (20,24,30,40,48,60)])
    else:
        # mark[i] is the height/shape at the START of the next waiting interval.
        v = np.log(mark[:,0])
        aux = np.column_stack([v[i],v[i]**2,v[i-1],v[i-2]])
        state = mark[i,1:] if mark.shape[1]>1 else np.column_stack([v[i-j] for j in (3,4,8)])
    return dict(y=y[i],hist=hist,clock=clock,local=local,aux=aux,state=state,
                mix=np.column_stack([lag[:,0]*aux[:,0],aux[:,0]*state[:,0]]),
                simple=roll[:,-1],origin=(i+start if t is None else t[i]))


def room(data,h):
    t,z = data[:,0],data[:,1]
    i = np.arange(144,len(z)-h)
    i = i[(np.abs(t[i+h]-t[i]-600*h)<=30*h)&(np.abs(t[i]-t[i-144]-86400)<=1800)]
    lag = np.column_stack([z[i-j] for j in (0,1,2,3,4,5,6,12,36,72,144)])
    clock = periodic(t[i],(86400,43200,604800,365.25*86400))
    local = np.column_stack([np.log1p(lag[:,:3]),(lag[:,0]-lag[:,1])**2,
                             np.sqrt(lag[:,0]),np.maximum(0,lag[:,0]-300)])
    env = data[:,2:6]
    aux = np.column_stack([env[i], env[i]-env[i-6], env[i]-env[i-36], env[i]-env[i-144]])
    fan = data[:,6]
    state = np.column_stack([fan[i-j] for j in (0,1,2,3,6,12,36)])
    mix = np.column_stack([aux[:,:4]*state[:,0,None],z[i]*state[:,0],
                           (z[i]-z[i-6])*state[:,0],z[i]*state[:,1]])
    return dict(y=z[i+h]-z[i],hist=lag,clock=clock,local=local,aux=aux,state=state,
                mix=mix,simple=np.zeros(len(i)),origin=t[i])


def subset(x,ix):
    return {k:v[ix] for k,v in x.items()}
