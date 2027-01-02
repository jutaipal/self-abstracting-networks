from mechanism import trial,Path,np,pd,zipfile,sys,json,sha256
from drift import replay
from mechanism_report import pick
wheel,=Path(sys.argv[1]).glob('islp*.whl')
out=Path(sys.argv[2])
out.mkdir()
with zipfile.ZipFile(wheel) as z:
    key='ISLP/data/Bikeshare.csv'
    df=pd.read_csv(z.open(key))
    digest=sha256(z.read(key)).hexdigest()
day=df.day.to_numpy()
assert np.all(np.diff(day)>=0) and not df.duplicated(['day','hr']).any()
env=df.workingday.to_numpy()
y=df.bikers.to_numpy(float)
h=df.hr.to_numpy(float)*np.pi/12
x=np.column_stack([np.sin(h),np.cos(h),env,df.temp,df.hum,df.windspeed,df.weekday,df.holiday])
parts=[(day>=a)&(day<b) for a,b in [(1,121),(128,166),(173,218),(225,264),(271,310),(317,366)]]
ix=[np.flatnonzero(parts[2]&(env==k)) for k in [0,1]]
width=min(map(len,ix))//2*2
parts[2][:]=False
for ids in ix:parts[2][ids[np.linspace(0,len(ids)-1,width,dtype=int)]]=True
for seed,shift in [(20107,0),(21313,0),(22433,0),(20107,1)]:
    d=trial(x,y,parts,1.,seed,shift,env=env,groups=day)
    d.update(digest=digest)
    path=out/f'bike_{seed}_{shift}.json'
    path.write_text(json.dumps(d,allow_nan=False)+'\n')
    d=replay(path)
    print(seed,shift,[(k,r['view'],round(r['test'],3),r['accepted']) for k in
        ['native','conditional','drift','pooled','rotated'] for r in [pick(d,1.05,k)]],flush=True)
