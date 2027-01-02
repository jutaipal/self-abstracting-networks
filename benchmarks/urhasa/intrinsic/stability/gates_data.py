"""No response-derived inputs. Dataset splits fixed across arms."""
from pathlib import Path
from hashlib import sha256
import zipfile
import numpy as np
import pandas as pd

def datasets(folder):
    wheel,=Path(folder).glob('islp*.whl')
    with zipfile.ZipFile(wheel) as z:
        for name in ('Auto','College','Wage','NYSE'):
            fn='ISLP/data/'+name+'.csv'
            d=pd.read_csv(z.open(fn))
            if name=='Auto':
                # Keep complete model years together. Purge exact repeat names from earlier periods.
                x=d[['cylinders','displacement','horsepower','weight','acceleration','year']].copy()
                x['Europe']=(d.origin==2).astype(int)
                x['Japan']=(d.origin==3).astype(int)
                y=d.mpg
                part=np.searchsorted([74,76,78,80],d.year,side='left')
                last=pd.Series(part).groupby(d.name).transform('max').to_numpy()
                use=part==last
                x,y,part=x[use],y[use],part[use]
                unit=.1
            elif name=='College':
                x=d[['Apps','Accept','Enroll','Top10perc','F.Undergrad','P.Undergrad','PhD','S.F.Ratio']].copy()
                x['Apps']=(d.Private=='Yes').astype(int)
                x=x.rename(columns={'Apps':'Private'})
                y=d.Outstate
                part=np.searchsorted([.4,.55,.70,.84],np.random.default_rng(26021).random(len(d)))
                unit=1.
            elif name=='Wage':
                x=pd.DataFrame(dict(age=d.age,year=d.year,education=d.education.str[0].astype(int),
                    married=(d.maritl.str[0]=='2').astype(int),job=d.jobclass.str[0].astype(int),
                    health=d.health.str[0].astype(int),insured=d.health_ins.str[0].astype(int),
                    college=(d.education.str[0]>='4').astype(int)))
                y=d.wage
                part=np.searchsorted([2005,2006,2007,2008],d.year)
                unit=.1
            else:
                assert pd.to_datetime(d.date).is_monotonic_increasing
                a=d.log_volume.to_numpy()
                chunks=[np.lib.stride_tricks.sliding_window_view(g,9) for g in
                    np.split(a,(np.array([.4,.55,.70,.84])*len(a)).astype(int))]
                part=np.repeat(np.arange(5),list(map(len,chunks)))
                vals=np.vstack(chunks)
                x=pd.DataFrame(vals[:,:8],columns=[f'lag{i}' for i in range(8,0,-1)])
                y=pd.Series(vals[:,8])
                unit=.001
            assert x.shape==(len(y),8) and np.isfinite(x.to_numpy(float)).all()
            yield name,x.to_numpy(float),y.to_numpy(float),[part==i for i in range(5)],unit,list(x.columns),sha256(z.read(fn)).hexdigest()
