"""Optional SIFT event replay. Only numpy, Python 3.10+ and public CSV inputs."""
from pathlib import Path
from datetime import date,timedelta
import csv,hashlib,json,os,sys,tempfile,subprocess,collections
import numpy as np

BASE='https://raw.githubusercontent.com/'
QSS=BASE+'kosukeimai/qss/3d6144d4c6fa29ff1fb0a7edb681490b22340bbb/PREDICTION/'
NFL=BASE+'nflverse/nfldata/1b527fd1a5d24414a8cd968e0625f1af75911b55/data/'
HASH={
  "games.csv": "a9591a1f0f31c340ec91ac94db9f7d9169fd4fb18cba53cc52d81c5d47f14995",
  "intrade08.csv": "ee82105c9d603f6f85225645e2d85a3954734d0bca3d7b29929d389015bb98bc",
  "intrade12.csv": "5aafa4b6d504a82527a234bac386cc6da6b7f6ac77bbeed35bb3ab93487d2bf8",
  "polls08.csv": "0e23f59fcbca61df98c40f74a765076ab631fd47982a9962abffb31c812c4e09",
  "polls12.csv": "5d0ea30d3388a76fb90ea0d62809b301a621cd090fdba87876a36a06073c3371",
  "pollsUS08.csv": "47b7b28e595f809424a71565cb98d65b329bf9f75d5c550f43fbdb24ab361f15",
  "pres08.csv": "8fa56815692027fe2a583745baa61c20a78ecb1e92a7fde27b713e95adcd499b",
  "pres12.csv": "35861ffa5310ce450069bc08749fa555b62b2614c4865275f661100b3c934db7"
}
SEED=20270102
D=timedelta
day=date.fromisoformat
mean=np.mean


def data(root,name):
    p=root/(name+'.csv')
    if not p.exists():
        url=(NFL if name=='games' else QSS)+p.name
        raw=subprocess.run(['curl','-fsS','--max-time','40','--max-filesize','4000000',url],
                           check=True,stdout=subprocess.PIPE).stdout
        if hashlib.sha256(raw).hexdigest()!=HASH[p.name]:
            raise ValueError('download checksum '+name)
        p.write_bytes(raw)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=HASH[p.name]:
        raise ValueError('cache checksum '+name)
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def quotes(rows):
    q=collections.defaultdict(list)
    for r in rows:
        if r['VolumeD'] not in ('NA','') and float(r['VolumeD'])>0 and r['PriceD']!='NA':
            q[r['state']].append((day(r['day']),float(r['PriceD'])/100))
    return {s:sorted(v) for s,v in q.items()}


def before(q,polls,cut,rival):
    # No outcome argument. Drop measurements after the cutoff before any aggregation.
    out={}
    for s,pairs in q.items():
        past=[(d,v) for d,v in pairs if 0<=(cut-d).days<14]
        margins=[float(r['Obama'])-float(r[rival]) for r in polls if r['state']==s
                 and 7<=(cut-day(r['middate'])).days<49 and 'election' not in r['Pollster'].lower()]
        if past and margins:
            d,v=past[-1]
            out[s]=[v,float(np.median(margins)),d.isoformat(),len(margins)]
    return out


def fit(X,y,penalty=0):
    a=np.column_stack((np.ones(len(y)),X))
    return np.linalg.lstsq(a.T@a+penalty*np.diag([0]+[1]*X.shape[1]),a.T@y,rcond=None)[0]


def pred(b,X):
    return b[0]+X@b[1:]


def vote(root,h):
    cohorts=[]
    for yr,e,rival in [('08','2008-11-04','McCain'),('12','2012-11-06','Romney')]:
        cut=day(e)-D(h)
        q=quotes(data(root,'intrade'+yr))
        polls=data(root,'polls'+yr)
        x=before(q,polls,cut,rival)
        trimmed=before({s:[pair for pair in v if pair[0]<=cut] for s,v in q.items()},
                       [r for r in polls if day(r['middate'])<=cut-D(7)],cut,rival)
        assert trimmed==x
        outcomes=data(root,'pres'+yr)
        assert all(float(r['Obama'])!=float(r[rival]) for r in outcomes)
        y={r['state']:int(float(r['Obama'])>float(r[rival])) for r in outcomes}
        states=sorted(x.keys() & y.keys())
        a=np.array([[x[s][0],x[s][1]/10] for s in states])
        cohorts.append((a,np.array([y[s] for s in states]),states,x))
    (A,y,_,_),(B,z,states,x)=cohorts
    def calibrate(cols):
        b=fit(A[:,cols],y,1)
        return np.clip(pred(b,B[:,cols]),0,1)
    forecasts=dict(price=B[:,0],poll=calibrate([1]),price_calibrated=calibrate([0]),
                   joint=calibrate([0,1]))
    forecasts['average']=(forecasts['price']+forecasts['poll'])/2
    return dict(training=len(y),test=len(z),cutoff=cut.isoformat(),
                brier={k:float(mean((v-z)**2)) for k,v in forecasts.items()},
                coefficients=fit(A,y,1).tolist(),
                rows={s:dict(inputs=x[s],actual=int(z[i]),forecasts={k:float(v[i]) for k,v in forecasts.items()})
                      for i,s in enumerate(states)})


def debate(root):
    polls=[(day(r['middate']),float(r['Obama'])-float(r['McCain']))
           for r in data(root,'pollsUS08') if r['Pollster'].strip()=='Gallup']
    q=quotes(data(root,'intrade08'))
    def change(v,t):
        pre=[x for d,x in v if 2<=(t-d).days<=5]
        post=[x for d,x in v if 2<=(d-t).days<=5]
        if pre and post:
            return float(mean(post)-mean(pre))
    def study(t):
        moves=[100*a for v in q.values() if (a:=change(v,t)) is not None]
        return dict(date=str(t),gallup_pp=change(polls,t),states=len(moves),
                    median_market_pp=float(np.median(moves)) if moves else None)
    t=day('2008-09-26')
    return dict(event=study(t),earlier_dates=[study(t-D(7*j)) for j in range(2,11)])


def history(rows):
    teams=collections.defaultdict(list)
    out=[]
    for r in sorted(rows,key=lambda r:r['gameday']):
        y=int(r['season'])
        if r['game_type']!='REG' or not 1999<=y<=2025 or not r['home_score'] or not r['away_score']:
            continue
        t=day(r['gameday'])
        a,b=[teams[y,r[k+'_team']] for k in ('home','away')]
        m=int(r['home_score'])-int(r['away_score'])
        if min(len(a),len(b))>=4:
            assert max(a[-1][0],b[-1][0])<t
            x=[float(mean([v for d,v in l[-4:]])) for l in (a,b)]
            x.extend([(b[-1][0]-a[-1][0]).days,int(r['location']=='Home')])
            out.append((r['game_id'],y,x,m,a,len(a)))
        a.append((t,m))
        b.append((t,-m))
    return out


def effects(rows):
    years=np.array([r[1] for r in rows])
    X=np.array([r[2] for r in rows])
    y=np.array([r[3] for r in rows])
    train=years<=2017
    def model(cols):
        b=fit(X[train][:,cols],y[train])
        return pred(b,X[~train][:,cols]),b
    base=float(mean(y[train]))
    full,b=model(list(range(4)))
    actual=y[~train]
    def mae(f):
        return float(mean(abs(actual-f)))
    gain=mae(base)-mae(full)
    rng=np.random.default_rng(SEED)
    groups=[np.flatnonzero(years[~train]==s) for s in np.unique(years[~train])]
    # Rotate predictions within each held-out season, preserving local order.
    null=[mae(base)-mae(np.concatenate([np.roll(full[g],rng.integers(1,len(g))) for g in groups]))
          for _ in range(499)]
    result=dict(train=int(train.sum()),test=len(actual),constant_mae=mae(base),model_mae=mae(full),
                shift_tail=(1+sum(v>=gain for v in null))/500,coef=b.tolist(),
                drop_mae_increase={k:mae(model([i for i in range(4) if i!=j])[0])-mae(full)
                       for j,k in enumerate(['home_form','away_form','rest_advantage','home_site'])})
    close=[(s,x,m>0,a[i+1][1],a[i-5][1],gid) for gid,s,x,m,a,i in rows
           if 0<abs(m)<=3 and i>=5 and i+1<len(a)]
    years=np.array([r[0] for r in close])
    X=np.array([r[1]+[int(r[2])] for r in close])
    train=years<=2017
    post={}
    for k,name in [(3,'next_margin'),(4,'earlier_placebo')]:
        y=np.array([r[k] for r in close])
        err=[]
        for a in (X[:,:-1],X):
            err.append(abs(y[~train]-pred(fit(a[train],y[train]),a[~train])))
        z=X[~train]
        obs=y[~train]
        groups=[np.flatnonzero(years[~train]==s) for s in np.unique(years[~train])]
        boot=[]
        for _ in range(999):
            idx=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
            boot.append(fit(z[idx],obs[idx])[-1])
        post[name]=dict(n=len(obs),heldout_association=float(fit(z,obs)[-1]),
                        season_interval=np.percentile(boot,[2.5,97.5]).tolist(),
                        heldout_mae_gain=float(mean(err[0]-err[1])))
    result['close_games']=post
    result['test_rows']=[[r[0],r[2],r[3],float(f)] for r,f in zip((r for r in rows if r[1]>2017),full)]
    result['close_rows']=[list(r) for r in close if r[0]>2017]
    return result


def run(root):
    raw=data(root,'games')
    rows=history(raw)
    replay=history([dict(r,home_score='75',away_score='1') if int(r['season'])>=2018 else r for r in raw])
    assert [r[:4] for r in rows if r[1]<2018]==[r[:4] for r in replay if r[1]<2018]
    first=next(a[0] for a in rows if a[1]==2018)
    assert next(r[2] for r in rows if r[1]==2018)==next(r[2] for r in history([
        dict(r,home_score='75') if r['game_id']==first else r for r in raw]))
    return dict(seed=SEED,hashes=HASH,elections={str(h):vote(root,h) for h in (7,28)},
                debate=debate(root),football=effects(rows))


if __name__=='__main__':
    out=Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        results=run(Path(sys.argv[2]) if len(sys.argv)>2 else Path(tmp))
    with out.open('x') as f:
        json.dump(results,f,sort_keys=True,allow_nan=False)
    print(out)
