from modes import *
from joint import revise
from scipy.special import expit

def fallback(x,y,v,rv,method,order):
    if method in ('local','stack','open'):
        return learner(x,y,v,rv,method,order)
    h=bound(moment(x,y)).reshape(T,-1)
    h=h/np.sqrt(dot(h,h)+1e-9)
    w=softmax(12*h@h.T-1e4*np.eye(T),axis=1)
    q=(w*w).sum(1,keepdims=True)
    shared=iterate(x,y,(w+q*np.eye(T))/(1+q),k=5)
    s=proj(x,shared[-1])
    private=iterate(x,y-s*dot(s,y)/(dot(s,s)+1e-9))
    bank=shared+private+[revise(x,y)]
    m=readout(v,rv,bank)
    if method=='energy':
        r=rv-proj(v,m)
        gain=(dot(rv,rv)-dot(r,r))/((r*r).mean(1,keepdims=True)+1e-9)
        m*=expit(.5*gain-len(bank))[:,:,None]
    return m,w

if __name__=='__main__':
    rows=[]
    for seed in range(28001,28017):
        for case in ['shared','unrelated','perm','aligned']:
            rows.extend(trial(seed,case,methods=['local','stack','open','fallback','energy'],learner=fallback))
        print(seed,flush=True)
        pd.DataFrame(rows).to_csv('fallback.tsv',sep='\t',index=False,float_format='%.8g')
    pd.DataFrame(rows).groupby(['case','method']).mean().drop(columns='seed').to_csv('fallback_means.tsv',sep='\t',float_format='%.6g')
