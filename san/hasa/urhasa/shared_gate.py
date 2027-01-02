"""One switch on a connected sum of complete frozen H-ASA term branches."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Group:
    mask: int
    column: int
    policy: str

    def encode(self,n):
        if not 0<self.mask<1<<n or not 0<=self.column<8:raise ValueError('outside alphabet')
        bits=format(self.mask,f'0{n}b')
        if self.policy=='mute':return '10'+bits
        if self.policy not in ('low','high'):raise ValueError('policy')
        return '11'+bits+format(self.column,'03b')+str(int(self.policy=='high'))

    @classmethod
    def decode(cls,w,n):
        if w=='0':return None
        mask=int(w[2:2+n],2)
        if w.startswith('10'):s=cls(mask,0,'mute')
        else:s=cls(mask,int(w[-4:-1],2),'high' if w[-1]=='1' else 'low')
        if s.encode(n)!=w:raise ValueError('malformed word')
        return s

    def apply(self,x,threshold,pred,terms):
        idx=[i for i in range(terms.shape[1]) if self.mask>>i&1]
        delta=terms[:,idx].sum(1)
        if self.policy=='mute':return pred-delta
        active=(x[:,self.column]>threshold[self.column])==(self.policy=='high')
        return np.where(active,pred,pred-delta)

def cluster(contribution,anchor):
    """Fit-only absolute-correlation neighbors, always include the anchor."""
    a=contribution-contribution.mean(0)
    z=a/np.maximum(1.e-12,np.linalg.norm(a,axis=0))
    score=np.abs(z.T@z[:,anchor])
    rest=[int(i) for i in np.argsort(-score,kind='stable') if i!=anchor]
    return sum(1<<i for i in [anchor]+[i for j,i in enumerate(rest) if j==0 or score[i]>=.5])

def select(rows,pool,e,mode):
    def key(i):
        r=rows[i]
        extra=0
        if mode=='repeat' and r['word'].startswith('11'):
            extra=4*(r['count']-1)
        return r['base']+len(r['word'])+extra,r['word']!='0',r['screen'],i
    return min((i for i in pool if rows[i]['screen']<=e),key=key,default=None)
