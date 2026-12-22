import csv,numpy as np
from history import run
rows=list(csv.reader(open('history.tsv'),delimiter='\t'))[1:]
assert len(rows)==336
assert np.allclose(np.array([r[4:] for r in rows[:14]],float),[r[4:] for r in run(62001,0)])
data=np.array([r[4:9] for r in rows],float).reshape(12,2,2,7,5)
for perm in range(2):
    for t in range(2):
        print('perm',perm,'step',[40,800][t],'iid transfer rare null nuisance')
        x=data[:,perm,t]
        for j in range(7):
            print(rows[j][3],x[:,j].mean(0).round(5))
            if j:
                diff=x[:,j]-x[:,0]
                print('delta',diff.mean(0).round(5),'SE',(diff.std(0,ddof=1)/np.sqrt(12)).round(5))
anchors=list(csv.reader(open('anchors.tsv'),delimiter='\t'))[1:]
assert len(anchors)==264
a=np.array([r[4:9] for r in anchors],float).reshape(12,2,11,5)
assert np.allclose(a[:,:,:2],data[:,:,:,0])
assert np.allclose(a[:,:,9],data[:,:,1,3])
for p in range(2):
    print('fixed anchors perm',p)
    for i in range(2,11):
        print(anchors[i][3],a[:,p,i].mean(0).round(5))
    for j in [3,4,6,7,9,10]:
        diff=a[:,p,j]-a[:,p,j-(j-2)%3]
        print(anchors[j][3],'minus alone',diff.mean(0).round(5),'SE',(diff.std(0,ddof=1)/np.sqrt(12)).round(5))
