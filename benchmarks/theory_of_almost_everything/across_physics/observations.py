"""Measured data products. No model fits here. Run from across_physics/."""
import os
from pathlib import Path
from dataclasses import dataclass
import io
import zipfile
import csv
import numpy as np
import pandas as pd
from measurements import DEV,TARGET,split,data

LAB_D=("Bennett5","Chwirut1","Nelson","Misra1a","Roszman1")
LAB_T=("Thurber","Hahn1","Kirby2","Eckerle4")
DEVSET=DEV+LAB_D
SEED=90311

@dataclass
class Task:
    name: str
    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    kind: str="random"

    def __post_init__(self):
        self.x=np.array(self.x,dtype=float,ndmin=2)
        self.y=np.array(self.y,dtype=float)
        self.group=np.unique(self.group,return_inverse=True)[1]
        assert len(self.group)==len(self.x)==len(self.y) and self.y.ndim==1
        assert np.isfinite(self.x).all() and np.isfinite(self.y).all()
        assert np.std(self.y)>0

    def parts(self,seed):
        if self.kind=="random":
            sets=split(self.group,seed)
        elif self.kind=="run":
            sets=tuple(self.group==j for j in [1,0,2])
        else:
            blocks=np.array_split(np.unique(self.group),5)
            sets=tuple(np.isin(self.group,b) for b in [np.concatenate(blocks[:3]),blocks[3],blocks[4]])
        assert all(m.any() for m in sets) and np.all(np.sum(sets,axis=0)==1)
        assert sum(len(np.unique(self.group[m])) for m in sets)==len(np.unique(self.group))
        return sets


def get():
    if "TAE_SNAPSHOT" in os.environ:
        from language import inputs
        path=Path(os.environ["TAE_SNAPSHOT"])
        df=pd.read_csv(path/"splits.tsv.gz",sep="\t",float_precision="round_trip")
        for s,x in inputs((path/"design.bin").read_bytes()):
            part=df[df.name==s].sort_values("i")
            kind="time" if s in ("CO2","Sunspots") else "run" if s=="CMS" else "random"
            yield Task(s,x,part.target.to_numpy(),part.group.to_numpy(),kind)
        return
    here=Path.cwd()
    for s in DEV+TARGET:
        try:
            os.chdir(here.parent)
            v,a,y,g,*_=data(s)
        finally:
            os.chdir(here)
        yield Task(s,np.c_[v[a.argmax(1)],v[a.argmin(1)]],y,g)
    for name in LAB_D+LAB_T:
        z=np.loadtxt("raw/"+name+".dat",skiprows=60)
        x=z[:,1:]
        group=np.unique(x,axis=0,return_inverse=True)[1]
        yield Task(name,x,z[:,0],group)
    raw=Path("raw")
    galaxies=[]
    with zipfile.ZipFile(raw/"sparc.zip") as fp:
        for i,f in enumerate(sorted(n for n in fp.namelist() if n.endswith("_rotmod.dat"))):
            m=np.loadtxt(io.BytesIO(fp.read(f)),ndmin=2)
            galaxies.append(np.c_[m[:,[0,3,4,5]],m[:,1],np.full(len(m),i)])
    u=np.vstack(galaxies)
    assert len(galaxies)==175 and np.all(u[:,0]>0)
    yield Task("SPARC",u[:,[0,1,2,3,5]],u[:,4],u[:,5])
    sn=pd.read_csv(raw/"pantheon.dat",sep=r"\s+",dtype={"CID":str})
    sn=sn[(sn.zHD>=.01)&(sn.MU_SH0ES>0)&(sn.MU_SH0ES_ERR_DIAG>0)]
    sn=sn.groupby("CID")[["zHD","MU_SH0ES"]].mean().sort_values("zHD")
    yield Task("Pantheon",sn[["zHD"]],sn.MU_SH0ES,np.arange(len(sn)))
    # Fixed-width binding energy / nucleon field from the printed Fortran format.
    rows=[]
    for line in (raw/"ame.txt").read_text().splitlines()[36:]:
        n,z,mass=map(int,[line[4:9],line[9:14],line[14:19]])
        assert n+z==mass
        binding=line[54:67]
        if "#" not in binding and n>=1 and z>=1:
            rows.append((n,z,float(binding)))
    b=np.array(rows)
    assert len(b)>2000 and len(np.unique(b[:,:2],axis=0))==len(b)
    yield Task("AME",b[:,:2],b[:,2],b[:,1])
    z=np.loadtxt(raw/"cmb.txt",usecols=(0,1))
    yield Task("Planck",z[:,:1],z[:,1],np.arange(len(z))//4)
    df=pd.read_csv(raw/"cmsd.csv",usecols=["Run","Event","M"])
    df=df.drop_duplicates(["Run","Event"])
    assert sorted(df.Run.unique())==[146510,146511,146514]
    edges=np.linspace(2.,110.,217)
    signals=[]
    for _,chunk in df.groupby("Run",sort=True):
        counts=np.histogram(chunk.M.to_numpy(),bins=edges)[0]
        signals.append(np.log1p(10000*counts/counts.sum()))
    yield Task("CMS",np.tile((edges[1:]+edges[:-1])/2,3)[:,None],
               np.concatenate(signals),np.repeat(np.arange(3),216),"run")
    z=np.loadtxt(raw/"mauna.txt")
    z=z[(z[:,0]>=1975)&(z[:,0]<=2021)&(z[:,4]>0)&(z[:,5]>0)&(z[:,3]>0)]
    yield Task("CO2",(z[:,0]+(z[:,1]-.5)/12)[:,None],z[:,3],z[:,0],"time")
    z=np.loadtxt(raw/"sunspots.csv",delimiter=",",skiprows=1)
    yield Task("Sunspots",z[:,1:2],z[:,2],(z[:,1]-1700)//11,"time")


if __name__=="__main__":
    for t in get():
        print(t.name,len(t.y),len(np.unique(t.group)),[m.sum().item() for m in t.parts(SEED)])
