"""Opt-in one-term gates for frozen symbolic H-ASA readouts."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Switch:
    term: int
    column: int
    policy: str

    def encode(self,n):
        if not 0<=self.term<n or not 0<=self.column<8:
            raise ValueError('term or column outside codebook')
        width=(n-1).bit_length()
        slot=format(self.term,f'0{width}b') if width else ''
        if self.policy=='mute':return '10'+slot
        if self.policy not in ('low','high'):raise ValueError('invalid policy')
        return '11'+slot+format(self.column,'03b')+str(int(self.policy=='high'))

    @classmethod
    def decode(cls,word,n):
        if word=='0':return None
        w=(n-1).bit_length()
        i=int(word[2:2+w] or '0',2)
        if word.startswith('10'):s=cls(i,0,'mute')
        else:s=cls(i,int(word[-4:-1],2),'high' if word[-1]=='1' else 'low')
        if s.encode(n)!=word:raise ValueError('noncanonical')
        return s

    def apply(self,raw,threshold,pred,contribution):
        if self.policy=='mute':return pred-contribution
        high=raw[:,self.column]>threshold[self.column]
        return np.where(high==(self.policy=='high'),pred,pred-contribution)


def contrasts(session,train,x):
    if session.task!='regression' or session.target_chart!='raw':
        raise ValueError('requires untransformed regression')
    a=session._build_design(train,session.active_features)[:,:-1]
    b=session._build_design(x,session.active_features)[:,:-1]
    return (b-a.mean(axis=0))*session.weights_


def choose(rows,indices,e,free=False):
    feasible=[i for i in indices if rows[i]['screen']<=e]
    if not feasible:return None
    def key(i):
        r=rows[i]
        return (r['base']+(0 if free else len(r['word'])),int(r['word']!='0'),r['screen'],i)
    return min(feasible,key=key)
