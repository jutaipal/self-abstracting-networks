"""Audit spectral refit rejections at the training checkpoint without using test truth."""
from jam_scale import *


if __name__=='__main__':
    with (OUT/'refit.tsv').open('w') as h:
        writer = csv.writer(h,delimiter='\t',lineterminator='\n')
        writer.writerow('kind seed proposed_train_gain accepted'.split())
        for k,(first,n,_) in STUDIES.items():
            gains = []
            for s in range(first,first+n):
                (w,y,start),_,_ = world(s,k,True)
                state = train(start,w,y,.5*rates(FORK,'gd'))
                U,V = state
                z = p.weak_axis(U,V)
                u,v = U@z,V@z
                g = w*(y-predict(state))
                a,b = p.analytical(w,g,u,v,'alternate',None)
                gain = p.gain(w,g,u,v,a,b)
                _,_,mode,_ = p.visit('alternate',w,g,U,V,None)
                assert (mode=='inject')==(gain>1e-10)
                gains.append(gain)
                writer.writerow([k,s,gain,int(mode=='inject')])
            print(k,'accepted',sum(x>1e-10 for x in gains),'of',n,'median proposed gain',np.median(gains))
