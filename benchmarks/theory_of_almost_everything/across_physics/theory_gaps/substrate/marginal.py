"""Locked remote-marginal diagnostics. Input mirror and count sources in README."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
DIGEST = '5a6b1853554ad508d35c795415d64922ed9e5bc0469f6052ad222486ad3566ff'


def delft(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    stamp = np.loadtxt(path, delimiter=',', usecols=0, dtype='datetime64[us]')
    data = np.loadtxt(path, delimiter=',', usecols=range(1,17), dtype=np.int64)
    assert data.shape == (4746,16)
    t1,c1,t2,c2,a,b,_,_,ra,rb,ea,eb,ma,mb = data[:,2:].T
    def window(time,channel,offset):
        relative = time - offset - np.where(channel==0,5426350,5425700)
        return (relative>=0)&(relative<52450)
    herald = window(t1,c1,0)&window(t2,c2,250000)&(c1!=c2)
    valid = ((ma==0)|(ma>250))&((mb==0)|(mb>250))&(ea==0)&(eb==0)
    keep = herald & valid
    # Use every eligible readout, including both no-click outcomes.
    click = lambda t: (t>10620)&(t<=14320)
    trials = np.column_stack((a,b,click(ra),click(rb)))[keep]
    assert len(trials)==245 and np.all(stamp[keep][1:]>=stamp[keep][:-1])
    a,b,x,y = trials.T
    assert np.sum((x^y)==(a&b))==196
    cube = np.zeros((2,2,2,2),dtype=np.int64)
    np.add.at(cube,(a,b,1-x,1-y),1)
    assert cube.reshape(4,4).tolist()==[[23,3,4,23],[33,11,5,30],[22,10,6,24],[4,20,21,6]]
    return trials,cube,dict(total=len(data),heralded=int(herald.sum()),eligible=len(trials))


def exact(table):
    # Two-sided Fisher test by the hypergeometric probability ratio recurrence.
    # Avoid integer products in the billions and cancellation of large log-factorials.
    (x,b),(y,d) = table.tolist()
    n,m,s = x+b,y+d,x+y
    lo = max(0,s-m)
    k = np.arange(lo,min(s,n),dtype=float)
    logp = np.empty(k.size+1)
    logp[0] = 0
    np.cumsum(np.log((n-k)*(s-k)/((k+1)*(m-s+k+1))),out=logp[1:])
    logp -= logp.max()
    p = np.exp(logp)
    return float(p[logp <= logp[x-lo]+1e-8].sum()/p.sum())


def blocked(trials,site,setting,rng):
    local,remote,outcome = trials[:,site],trials[:,1-site],trials[:,2+site]
    ix = local==setting
    n = int(ix.sum())
    n1 = int(remote[ix].sum())
    hits = int(outcome[ix].sum())
    # With fixed marginal counts |rate_1 - rate_0| is proportional to this integer.
    stat = lambda z: abs(n*z - n1*hits)
    obs = stat(int(remote[ix] @ outcome[ix]))
    # Drawing a hypergeometric overlap is exactly the conditional permutation
    # of remote labels within each chronological block and fixed local setting.
    z = np.zeros(19999,dtype=np.int64)
    for i in range(0,len(ix),20):
        mask = ix[i:i+20]
        a = int(outcome[i:i+20][mask].sum())
        b = int(mask.sum())-a
        r = int(remote[i:i+20][mask].sum())
        if r:
            z += rng.hypergeometric(a,b,r,size=len(z))
    return float((1+np.sum(stat(z)>=obs))/(1+len(z)))


def holm(rows,key):
    top = 0.
    for i,row in enumerate(sorted(rows,key=lambda r:r[key])):
        top = min(1.,max(top,(len(rows)-i)*row[key]))
        row[key+'_holm'] = top


def run(trials,cube):
    raw = np.loadtxt(HERE/'vienna.csv',delimiter=',',dtype=np.int64,skiprows=1)
    cubes = {'Delft':cube}
    for j,num in zip((6,7,8),(3843698536,3502784150,9994696192)):
        v = raw[raw[:,0]==j]
        assert (2*v[:,1]+v[:,2]).tolist()==list(range(4))
        assert v[:,3:].sum()==num
        cubes['Vienna'+str(j)] = v[:,3:].reshape(2,2,2,2)
    rng = np.random.default_rng(872101)
    rows = []
    for run_id,c in cubes.items():
        for site,u in enumerate((c,c.transpose(1,0,3,2))):
            for setting in range(2):
                table = u[setting].sum(axis=2)
                rate = table[:,0]/table.sum(axis=1)
                entry = dict(run=run_id,local='AB'[site],setting=setting,
                             counts=table.tolist(),rate=rate.tolist(),
                             difference=float(rate[1]-rate[0]),fisher=exact(table))
                if run_id=='Delft':
                    assert abs(entry['fisher']-fisher_exact(table).pvalue)<1e-10
                    entry['block'] = blocked(trials,site,setting,rng)
                rows.append(entry)
    holm(rows,'fisher')
    holm(rows[:4],'block')
    return rows


if __name__=='__main__':
    folder = Path(sys.argv[1])
    if len(sys.argv)>2:
        trials,cube,meta = delft(Path(sys.argv[2]))
        np.savetxt(folder/'delft.csv',trials,fmt='%d',delimiter=',',
                   header='a,b,detect_A,detect_B',comments='')
        print(meta)
    else:
        trials = np.loadtxt(HERE/'delft.csv',delimiter=',',skiprows=1,dtype=np.int64)
        a,b,x,y = trials.T
        cube = np.zeros((2,2,2,2),dtype=np.int64)
        np.add.at(cube,(a,b,1-x,1-y),1)
    rows = run(trials,cube)
    controls = {'balanced':exact(np.array([[25,25],[25,25]])),
                'perfect':exact(np.array([[50,0],[0,50]]))}
    assert controls['balanced']==1. and controls['perfect']<1e-25
    assert len(rows)==16
    (folder/'marginal.json').write_text(json.dumps(dict(controls=controls,tests=rows),indent=2)+'\n')
    for t in rows:
        print(t['run'],t['local'],t['setting'],t['difference'],t['fisher'],t['fisher_holm'],
              t.get('block'),t.get('block_holm'))
