"""Independent feedforward architecture. Strongest H1 to H2 connections, no recurrence."""
from mine import *
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from train import DIMS
from sklearn.exceptions import ConvergenceWarning
import warnings
x,y=load_digits(return_X_y=True)
tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=3100)
x=(x/16).astype('f')
rows=[]
for animal in ['worm','fly']:
    n,b=DIMS[animal][:2]
    proj=pd.read_csv('projections.tsv',sep='\t')
    edges_count=int(proj[(proj.animal==animal)&(proj['from']=='early')&(proj.cut==1)].iloc[0].edges)
    for seed in range(8101,8107):
        net=MLPClassifier(hidden_layer_sizes=(n,b),random_state=seed,batch_size=96,max_iter=30,tol=0,n_iter_no_change=31)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            net.fit(x[tr],y[tr])
        acc=net.score(x[te],y[te])
        w=net.coefs_[1]
        a=np.zeros_like(w,bool)
        a.flat[np.argpartition(abs(w).ravel(),-edges_count)[-edges_count:]]=True
        ma=np.zeros((n+b,n+b),bool);ma[:n,n:]=a
        net.coefs_[1]*=a
        cut=net.score(x[te],y[te])
        G=nx.from_numpy_array(ma,create_using=nx.DiGraph)
        ob=tally(n+b,*edges(ma))[14:19]
        counts=[]
        for j in range(39):
            s,t,_=fm.randomized(G,15,seed=seed*100+j).arrays()
            assert (s<n).all() and (t>=n).all()
            counts.append(tally(n+b,s,t)[14:19])
        for k,metric in enumerate(names[14:19]):
            null=np.array(counts)[:,k]
            rows.append([animal,seed,acc,cut,edges_count,metric,ob[k],null.mean(),null.min(),null.max()])
        print(animal,seed,acc,cut,ob[0],np.mean(counts,0)[0],flush=True)
pd.DataFrame(rows,columns='animal seed accuracy pruned edges metric observed expected min_null max_null'.split()).to_csv('mlp.tsv',sep='\t',index=False)
