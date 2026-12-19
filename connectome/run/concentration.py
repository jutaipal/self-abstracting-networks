from mine import *
from scipy.sparse import csr_matrix
rows=[]
for animal,level in itertools.product(['worm','fly'],['early','higher']):
    w,lab,side=circuit(animal,level)
    a=csr_matrix((w>0).astype(np.int64))
    common=(a@a.T).toarray()
    i,j=np.where(np.triu(common,1)>=2)
    n=common[i,j]
    rect=n*(n-1)//2
    ref=pd.read_csv(f'tables/{animal}_{level}_bio_0_1_degree.tsv',sep='\t')
    assert rect.sum()==ref.bifan[0] and len(n)==ref.share2[0]
    labels=[' + '.join(sorted([x,y])) for x,y in zip(lab[i],lab[j])]
    z=pd.DataFrame(dict(pair=labels,rect=rect,shared=n)).groupby('pair').agg({'rect':['sum','size'],'shared':'max'})
    z.columns=['rectangles','pairs','max_common']
    z['fraction']=z.rectangles/rect.sum()
    print(animal,level,z.sort_values('fraction',ascending=False).head(6),flush=True)
    for k,r in z.iterrows():rows.append([animal,level,k,*r])
    print('half requires',np.searchsorted(np.cumsum(np.sort(rect)[::-1]),rect.sum()/2)+1,'of',len(rect),'pairs')
    for role,deg in [('out',np.ravel(a.sum(1))),('in',np.ravel(a.sum(0)))]:
        # remove the top 5% by rank, including ties
        cutoff=np.sort(deg)[-int(np.ceil(len(deg)*.05))]
        keep=deg<cutoff
        run(animal,level+'no'+role,'bio',0,1,(w[np.ix_(keep,keep)]>0),lab[keep],side[keep],'degree',49)
pd.DataFrame(rows,columns=['animal','level','sender_pair','rectangles','pairs','max_common','fraction']).to_csv('senders.tsv',sep='\t',index=False)
