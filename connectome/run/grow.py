"""Class-labelled Autoseed screen with minimum-image support."""
from mine import *
def show(key,labels):
    lab,flat=key
    a=np.array(flat).reshape(len(lab),-1)
    nodes=' '.join(chr(65+i)+'='+labels[t] for i,t in enumerate(lab))
    edges=' '.join(chr(65+i)+'>'+chr(65+j) for i,j in zip(*np.nonzero(a)))
    return nodes+' | '+edges
rows=[]
for name,level,cut in [('worm','whole',1),('fly','relay',3),('fly','higher',3)]:
    mat,lab,_=circuit(name,level)
    G=nx.from_numpy_array(mat>=cut,create_using=nx.DiGraph)
    nx.set_node_attributes(G,dict(enumerate(lab)),'label')
    group=lambda u,v,d:(lab[u],lab[v])
    nulls=[fm.randomized(G,swaps_per_edge=15,seed=6370+i,group=group) for i in range(49)]
    res,labels=fm.grow(G,nulls,3,4,min_count=5,threads=1,support='mni',score='ratio',z_min=2.)
    for k,rr in res.items():
        print(name,level,k,len(rr),flush=True)
        for key,score,obs,exp in rr:
            rows.append([name,level,cut,k,obs,exp,score,show(key,labels)])
    pd.DataFrame(rows,columns=['animal','circuit','threshold','size','observed_mni','expected_mni','smoothed_ratio','motif']).to_csv('seeds.tsv',sep='\t',index=False)
