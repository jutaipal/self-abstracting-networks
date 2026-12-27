"""Independent graph count, split, transfer and saved decision checks."""
import csv
import networkx as nx
from jam_scale import *


def audit_graph(seed,kind):
    (w,y,start),_,_ = world(seed,kind,True)
    z = train(start,w,y,.5*rates(FORK,'gd'))
    block = edge_mse(z,w,y)
    _,degree,motif,peak = graph(block)
    G = nx.DiGraph()
    for a in range(K):
        for b in range(K):
            if a!=b:
                G.add_edge(a,b,hot=1+int(block[a,b]>.8**2))
    for j in range(K):
        nx.set_node_attributes(G,{a:int(j==a) for a in G},'root')
        counts,labs = ag.count_fragments(G,3,label='root',edge_label='hot')
        counts = {k:v for k,v in counts.items() if sum(k[0])==1}
        assert labs==[0,1] and sum(counts.values())==21
        for saved,weights in ((motif,WEIGHTS),(peak,PEAKS)):
            np.testing.assert_allclose(saved[j],sum(weights.get(k,0)*v for k,v in counts.items()),atol=1e-12)
        total = sum(v*sum(int(name(k)[i]) for i in (1,3,4,5)) for k,v in counts.items())
        assert total==degree[j]*(K-2)
    print(kind,'all eight rooted motif scores match autoseed_graph')


def audit_sites(kind):
    with (OUT/(kind+'_events.tsv')).open() as h:
        events = list(csv.DictReader(h,delimiter='\t'))
    with (OUT/(kind+'_sites.tsv')).open() as h:
        residual = np.array([float(r['residual']) for r in csv.DictReader(h,delimiter='\t')]).reshape(-1,K)
    first,n,_ = STUDIES[kind]
    for seed in range(first,first+n):
        choices = {}
        for e in events:
            if int(e['seed'])==seed:
                choices.setdefault(e['arm'],[]).append(int(e['site']))
                if e['arm']=='guard':
                    assert e['restored'] in ('0','1')
        order = np.argsort(-residual[seed-first])
        assert choices['fixed_order']==list(order[:3]) and len(set(choices['random_three']))==3
        for arm in ('adaptive','guard','adaptive_wave'):
            assert choices[arm][0]==order[0]
    print(kind,n,'initial priorities, fixed and random sites, and rollback flags passed')


if __name__=='__main__':
    np.testing.assert_allclose(SCHEDULE.mean(1),.09)
    for s in range(88101,88125):
        (w,y,z),(c,_),(t,h) = world(s,'two')
        (u,v,q),(d,_),(e,g) = world(s,'scramble')
        for a,b in [(w,u),(z,q),(c,d),(t,e),(h,g),(y[~CROSS],v[~CROSS])]:
            np.testing.assert_array_equal(a,b)
    print('step budgets and 24 matched structured corruption controls passed')
    for kind,(first,_,_) in STUDIES.items():
        audit_graph(first,kind)
        audit_sites(kind)
