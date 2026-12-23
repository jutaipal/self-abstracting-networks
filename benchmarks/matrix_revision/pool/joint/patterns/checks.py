from transfer import *
from patterns import trial as binary
from xml.etree import ElementTree as ET
g=np.random.default_rng(935)
p,y,a=g.normal(size=(3,704,T))
for known in [a,None]:
    d=gain(p,y,known)
    for i,j in [(2,5),(7,7),(0,9)]:
        b=np.ones((704,1))
        if known is not None:b=np.column_stack((b,known[:,j]))
        def loss(x):
            fit=np.linalg.lstsq(x[:192],y[:192,j],rcond=None)[0]
            return np.mean((x[192:]@fit-y[192:,j])**2)
        np.testing.assert_allclose(d[i,j],loss(b)-loss(np.column_stack((b,p[:,i]))),atol=1e-9)
binary(32001)
group,scores=probe(33001,'aligned')
df=pd.read_csv('transfer.tsv',sep='\t')
for key,m in scores.items():
    for kind,v in summarize(m,group):
        np.testing.assert_allclose(df.query("seed==33001 and case=='aligned' and matrix==@key and edge==@kind").value.iloc[0],v,atol=1e-6)
assert len(ET.parse('transfer.svg').findall('.//{*}rect'))==865
print('Passed direct binary and linear gain comparisons, replay and SVG cell count')
