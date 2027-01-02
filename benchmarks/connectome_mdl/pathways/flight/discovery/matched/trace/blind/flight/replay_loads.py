"""A distinct physical test using Erickson et al.'s two paired robotic wingbeat replays."""
import hashlib,zipfile,sys,io,importlib.util
from pathlib import Path
import numpy as np,pandas as pd
from inputs import save
from model import fit,predict,save_book
from extract import check
SHA='652a40907a2e29a8a78a2c29df0d320a3b3e5b5bf14eabfcbb6a8f92485f393c'
def load(folder):
    # Source is the authors' pinned transform, externally supplied and hash checked before use.
    src=folder/'robo_analysis.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==SHA
    spec=importlib.util.spec_from_file_location('replay_source',src)
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    check(folder/'robot.zip','e8ba403ae909bf8d1ea64f5b46a5349d')
    archive=zipfile.ZipFile(folder/'robot.zip')
    obj=lib.RoboAnalysis()
    obj.g=9800.;obj.mass=1.034e-6;obj.rho_fly=1.18e-9;obj.rho_robo=880.e-9;obj.R_fly=2.7;obj.R_robo=250.
    obj.set_body_cg(np.array([.03604015,0.,-.23981816]));obj.set_srf_angle(-(65/180)*np.pi)
    for state in ['baseline','stim']:
        for side in ['L','R']:
            name=f'1070_{side}_{state}_wb_n_0'
            q=np.loadtxt(io.BytesIO(archive.read(f'robofly/1070/inputs/{name}.txt')),delimiter=',')
            path=Path(archive.extract(f'robofly/1070/results/{name}_results.mat',folder))
            obj.load_mat_file(path.parent,path.name,gain_factor=1.)
            obj.add_freq_and_scaling(freq_fly=q[0:1,4],n_wbs=7)
            obj.convert_to_SRF(0.,-(13/180)*np.pi,wing_side=side)
            obj.add_data_to_list_means()
    kin=np.stack(obj.wingkin_SRF_list_means).transpose(0,2,1)
    loads=np.stack(obj.FT_SRF_list_means).transpose(0,2,1)
    freq=np.ravel(obj.freq_list_means)
    for i in [0,2]:
        assert freq[i]==freq[i+1]
        loads[i:i+2,:,:3]*=float(np.ravel(obj.F_scaling_list_means[i])[0])/(obj.mass*obj.g)
        loads[i:i+2,:,3:]*=float(np.ravel(obj.M_scaling_list_means[i])[0])/(obj.mass*obj.g*obj.R_fly)
    bilateral=loads[::2]+loads[1::2]
    for i in range(6):
        for j,z in enumerate(lib.bilateral_force_traces(obj,i)):
            np.testing.assert_allclose(z['trace'],bilateral[j,:,i],atol=1e-11)
    print('templates',kin.shape,loads.shape,freq,flush=True)
    return kin,loads,bilateral,freq
def run(folder,out):
    x,y,bilateral,freq=load(folder)
    # The same mechanical map for both wings after undoing the published reflection.
    reflection=np.array([1,-1,1,-1,1,-1])
    y[1::2]*=reflection
    N=x.shape[1]
    # Fixed-phase queries. Angle histories of the preceding ~1/16 cycle, no measured loads as inputs.
    pos=np.floor(np.arange(96)*N/96).astype(int)
    h=np.stack([np.roll(x,k,axis=1)[:,pos,:3] for k in [N//16,N//32,0]],axis=2).reshape(384,3,3)
    target=y[:,pos].reshape(384,6)
    tr=np.arange(384)<96;va=(np.arange(384)>=96)&(np.arange(384)<192)
    m,lin=fit(h,target,tr,va,True)
    pred={}
    for name,w in [('urhasa',m),('linear',lin)]:
        u=predict(w,h[192:]).reshape(2,96,6)
        pred[name]=u[0]+u[1]*reflection
    truth=bilateral[1,pos]
    pred['repeat']=bilateral[0,pos]
    summary=dict(frequency=freq,baseline=bilateral[0].mean(0),stimulated=bilateral[1].mean(0),
                 effect=(bilateral[1]-bilateral[0]).mean(0),terms=m['terms'],rmse={},estimated_effect={})
    frame=pd.DataFrame({'phase':pos/N})
    for name,z in dict(observed=truth,**pred).items():
        for j,lab in enumerate(['Fx','Fy','Fz','Mx','My','Mz']):frame[name+'_'+lab]=z[:,j]
        summary['rmse'][name]=np.sqrt(((z-truth)**2).mean(0))
        summary['estimated_effect'][name]=(z-pred['repeat']).mean(0)
    save_book(out/'robot_models.json.gz',dict(joint=m,linear=lin))
    frame.to_csv(out/'replay.csv',index=False)
    print(summary)
    save(out/'robot.json',summary)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
