import itertools,random,unittest
from graph_autoseed import classify,neighbourhood,key,connected,delete,decode
from replay_autoseed import records,screen
class Check(unittest.TestCase):
    def test_dna(self):
        g=(2,4,8,16,0)
        words=list(itertools.product(range(4),repeat=5))
        buckets={}
        for w in words:
            for k in neighbourhood(g,w):buckets.setdefault(k,set()).add(w)
        for w in words:
            got=set().union(*(buckets[k] for k in neighbourhood(g,w)))-{w}
            expect={w[:i]+(c,)+w[i+1:] for c in range(4) for i in range(5)}
            expect.update((c,)+w[:-1] for c in range(4))
            expect.update(w[1:]+(c,) for c in range(4))
            self.assertEqual(got,expect-{w})
    def test_directed(self):
        rng=random.Random(751)
        for n in range(3,9):
            roles=(0,)*(n-2)+(1,1)
            graphs={}
            for j in range(24):
                g=tuple((rng.randrange(1<<n)|1)&~(1<<i) for i in range(n))
                order=list(range(n-2));rng.shuffle(order);order.extend([n-1,n-2])
                h=tuple(sum(((g[i]>>v)&1)<<b for b,v in enumerate(order)) for i in order)
                graphs[2*j]=g;graphs[2*j+1]=h
                self.assertEqual(key(g,roles),key(h,roles))
            forward={};reverse={}
            for j,full,links in records(graphs,roles):
                g=graphs[j]
                ref=[key(delete(g,i),roles[:i]+roles[i+1:]) for i in range(n) if connected(delete(g,i))]
                self.assertEqual(len(links),len(ref))
                for x,y in zip([full]+links,[key(g,roles)]+ref):
                    self.assertEqual(forward.setdefault(x,y),y)
                    self.assertEqual(reverse.setdefault(y,x),x)
    def test_peaks(self):
        scores={(1,):50,(3,):4,(15,):1}
        self.assertEqual(screen((),scores),({(1,)},{(3,):(1,)},set()))
        scores[(3,)]=50
        self.assertEqual(screen((),scores),(set(),{},{(1,),(3,)}))
        self.assertEqual(screen((),{(1,):0,(3,):-10}),(set(),{},set()))
    def test_permutation(self):
        a=decode((48,224,7,896));b=decode((7,96,448,896))
        self.assertEqual(key(a),key(b))
        self.assertNotEqual(key((6,0,0)),key((0,1,1)))
    def test_equivalence(self):
        import local_extension as le
        norm=le.normalizer(4,tuple(itertools.permutations(range(4))))
        rng=random.Random(77)
        scores={norm((rng.randrange(1,256),rng.randrange(1,1024))):rng.randrange(-2,20) for _ in range(300)}
        graphs={p:(decode(p),(0,)*4+(2,2)) for p in scores}
        self.assertEqual(screen((),scores),classify(graphs,scores))
    def test_rare(self):
        g=(2,4,8,16,0)
        words=['AAAAA','CCCCC','AAAAC','AACCC']
        patterns={w:(g,tuple(w)) for w in words}
        scores=dict(zip(words,[100000,10,9,-1]))
        self.assertEqual(classify(patterns,scores),({'AAAAA','CCCCC'},{'AAAAC':'AAAAA'},set()))
    def test_replay(self):
        from pathlib import Path
        import tempfile
        from replay_autoseed import replay
        with tempfile.TemporaryDirectory() as t:
            folder='a'*24
            p=Path(t)/folder;p.mkdir()
            (p/'scores.tsv').write_text('path\texcess\tadjusted_p_positive\n(1,)\t4\t0.001\n(3,)\t5\t0.001\n(7,)\t6\t0.001\n')
            d=dict(parameters=dict(draws=1999,alpha=.05,max_tests=10,motif=4095),
                   rows=[dict(parent=[],path=[1],cache=folder,**{'pass':True})])
            row,=replay(d,Path(t))
            self.assertEqual(row['legacy_only'],[(1,)])
            self.assertEqual(row['new_only'],[(3,),(7,)])
