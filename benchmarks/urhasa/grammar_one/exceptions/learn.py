"""Separate experimental design from the hidden numerical service."""
from itertools import combinations
import numpy as np
from fit import save
from incomplete.prepare import Replay
from .rules import OUT,LANG,QUESTIONS,fit,acquire


def masked(seed):
    rng=np.random.default_rng(seed)
    sensor=Replay()
    x=np.full((22,12),-1,dtype=int)
    for i in range(len(x)):
        for k in (0,4,8,1+5*int(rng.integers(3)),*rng.choice(QUESTIONS,2,replace=False)):
            x[i,k]=sensor.read(i,k)
    return x,sensor.logs


def run():
    table={}
    for seed in range(86201,86217):
        x,logs=masked(seed)
        record=dict(initial=logs,visible=x.tolist())
        for arm in ('off','on','random'):
            sensor=Replay()
            def read(i,j):
                bit=sensor.read(i,j)
                return bit,int(sensor.logs[-1][2])
            record[arm]=acquire(x,arm,seed,read)
        table[str(seed)]=record
    save(OUT/'locked.json',dict(language=LANG,experiments=table))
    print('saved',len(table),'paired designs',len(LANG),'implications')


if __name__=='__main__':
    run()
