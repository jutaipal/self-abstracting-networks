from conditional import *
from scipy.stats import t

def contrasts(prefix,comparisons):
    df=pd.read_csv(prefix+'.tsv',sep='\t')
    assert not df.duplicated(['seed','case','method']).any()
    assert df.groupby(['case','method']).size().eq(16).all()
    rows=[]
    for case,block in df.groupby('case'):
        for metric in (['weak_axis'] if 'weak_axis' in block else [])+['mse','false','weak','private','axes','private_axis','absent_weak','absent_private','ms']:
            wide=block.pivot(index='seed',columns='method',values=metric)
            for model,base in comparisons:
                d=wide[model]-wide[base]
                if not d.count(): continue
                assert d.count()==16
                h=t.ppf(.975,15)*d.sem()
                rows.append([case,metric,model,base,d.mean(),d.mean()-h,d.mean()+h])
    pd.DataFrame(rows,columns='case metric model base delta lo hi'.split()).to_csv(prefix+'_pairs.tsv',sep='\t',index=False,float_format='%.7g')

if __name__=='__main__':
    df=pd.read_csv('conditional_fresh.tsv',sep='\t')
    assert len(df)==672
    pd.testing.assert_frame_equal(pd.DataFrame(run(29001,'mixed')).drop(columns='ms'),df.iloc[:7].drop(columns='ms'),rtol=1e-7,atol=1e-9)
    from fallback import fallback
    old=list(trial(29001,'shared',methods=['energy'],learner=fallback))[0]
    match=df.query('seed==29001 and case=="shared" and method=="five_energy"').iloc[0]
    for col in ['mse','weak','private','false','axes']:np.testing.assert_allclose(old[col],match[col])
    # Direct observation-space reference, including the empty model
    g=np.random.default_rng(423)
    x=g.normal(size=(T,20,32))
    y=g.normal(size=(T,20))
    b=g.normal(size=(3,T,32,32))
    b[2]=b[1]
    got=evidence(x,y,b,'average')
    vals=[]; mats=[]
    for mask in product([0,1],repeat=3):
        a=np.stack([proj(x,m) for m in b],axis=-1)
        scales=np.sqrt((a*a).sum(1,keepdims=True)+1e-8)
        a=a*mask/scales
        cov=np.eye(20)+20*a@a.transpose(0,2,1)
        u=np.linalg.solve(cov,y[:,:,None])
        vals.append(-.5*(np.linalg.slogdet(cov)[1]+20*np.log((u[:,:,0]*y).sum(1)+1e-10)))
        coef=20*(a.transpose(0,2,1)@u)[:,:,0]/scales[:,0,:]
        mats.append((b*coef.T[:,:,None,None]).sum(0))
    want=(np.array(mats)*softmax(np.array(vals),axis=0)[:,:,None,None]).sum(0)
    np.testing.assert_allclose(got,want,rtol=1e-8,atol=1e-10)
    contrasts('conditional_fresh',[('five_average','five_energy'),('six_average','six_energy'),('six_energy','five_energy'),('six_average','five_energy')])
    print('Passed seed replay, original baseline and observation-space posterior with duplicates')
