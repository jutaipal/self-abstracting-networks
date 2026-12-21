from fallback import *
from scipy.stats import t
df=pd.read_csv('fallback.tsv',sep='\t')
assert len(df)==16*4*5 and not df.duplicated(['case','method','seed']).any()
ref=pd.DataFrame(trial(28001,'shared',methods=['local','stack','open','fallback','energy'],learner=fallback))
pd.testing.assert_frame_equal(ref.drop(columns='ms'),df.iloc[:5].drop(columns='ms'),rtol=1e-7,atol=1e-8)
rows=[]
for case,block in df.groupby('case'):
    for measure in ['mse','weak','private','private_axis','axes','false','ms']:
        wide=block.pivot(index='seed',columns='method',values=measure)
        for base in ['stack','local','open','fallback']:
            d=wide.energy-wide[base]
            if not d.count(): continue
            assert d.count()==16
            half=t.ppf(.975,15)*d.sem()
            rows.append([case,measure,base,d.mean(),d.mean()-half,d.mean()+half])
pd.DataFrame(rows,columns='case measure base delta low high'.split()).to_csv('fallback_pairs.tsv',sep='\t',index=False,float_format='%.7g')
