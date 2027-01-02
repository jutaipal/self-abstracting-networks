"""Run inside the pinned, patched Gemini tree. Frozen detector, fresh controls."""
from pathlib import Path
import json
import numpy as np
from san.hasa import CrossRepresentationDetector

out = Path("results")
d = CrossRepresentationDetector(bank_bits=8192)
records = []
for seed in [729137,731021,731063]:
    for n, reps in [(106,32),(846,12)]:
        for j in range(reps):
            rng = np.random.default_rng([seed,n,j])
            u,g = rng.random(n),rng.normal(size=n)
            hop = rng.integers(-6,7,size=n-1)
            centers = np.array([-10.,-9.8,10.,10.2])
            samples = [g[:-1],np.diff(np.sort(u)),np.diff(np.sort(np.exp(g))),
                       np.diff(np.sort(np.exp(g*1.6))),
                       17.391+0.37*hop+rng.normal(0,0.03,n-1),
                       rng.choice(centers,n-1)+rng.normal(0,0.02,n-1)]
            for name,x in zip(("normal","uniform","lognormal","skew","lattice","cluster"),samples):
                r = d.scan_graph_origin(x[:800],seed=6000+j)
                assert r["graph_identified"] is False
                records.append([seed,n,j,name,int(r["pattern_candidate"]),int(r["detected"]),
                                r["replicated_cells"],int(r["replicated_clusters"]),
                                r["z_lattice_comb"],r["z_ultrametric_collapse"]])
    selected = [v for v in records if v[0]==seed]
    path = out/f"controls_{seed}.tsv"
    path.write_text("seed\tn\trep\tcase\told\tnew\tcells\tclusters\tlattice_z\tultra_z\n"+
                    "".join("\t".join(map(str,v))+"\n" for v in selected))
    for name in dict.fromkeys(row[3] for row in selected):
        print(seed,name,np.sum([r[4:6] for r in selected if r[3]==name],axis=0),flush=True)

# Two disjoint shift blocks with the same 3,600-bit length.
# Within a segment the starting positions overlap, so hits are not iid.
trials = []
for start in (200,4300):
    for offset in range(start,start+100):
        seq = d.bank["pi"][offset:offset+3600]
        words = np.fromiter((int(seq[k:k+8],2) for k in range(0,3600,8)),float)
        dt = -np.log((words+0.5)/256)
        hit = d.scan_digits("".join(np.where(dt>=np.median(dt),"1","0")))
        trials.append([offset,hit.constant,hit.detected,hit.offset,hit.stride,hit.mdl_gain_bits])
(out/"digit_shifts.json").write_text(json.dumps(trials)+"\n")
for start in (0,100):
    print("pi candidate",sum(r[1]=="pi" and r[2] for r in trials[start:start+100]))

# Separately reproduce the 4,000-bit review protocol.
review = []
for offset in range(200,300):
    seq = d.bank["pi"][offset:offset+4000]
    dt = -np.log((np.fromiter((int(seq[k:k+8],2) for k in range(0,4000,8)),float)+0.5)/256)
    hit = d.scan_digits("".join(np.where(dt>=np.median(dt),"1","0")))
    review.append([offset,hit.constant,hit.detected,hit.offset,hit.stride,hit.mdl_gain_bits])
(out/"review_shifts.json").write_text(json.dumps(review)+"\n")
print("Review pi",sum(r[1]=="pi" and r[2] for r in review))

# Deliberately alter test targets only. The three prediction vectors
# must remain identical at the stored precision. Independent feature and target arrays.
import run_astro_discovery as astro
from tempfile import TemporaryDirectory
rng = np.random.default_rng(731321)
X = rng.normal(size=(320,3))
y = 2*X[:,0]+X[:,2]+rng.normal(0,0.2,len(X))
with TemporaryDirectory() as folder:
    root = Path(folder)
    astro.OUT_DIR = root
    rows = []
    for i,test in enumerate((y[240:],rng.permutation(y[240:]))):
        astro.run_umgp_and_session(str(i),X[:240],y[:240],X[240:],test,
                                   ["a","b","c"],seed=7359,groups=np.repeat(np.arange(120),2))
        rows.append(np.loadtxt(root/f"{i}.tsv"))
    assert np.array_equal(rows[0][:,1:],rows[1][:,1:])
    assert not np.array_equal(rows[0][:,0],rows[1][:,0])
    assert np.std(rows[0][:,1])>0
    np.savetxt(out/"leakage.tsv",np.column_stack((rows[0],rows[1][:,0])),
               header="test_y san projector shuffle permuted_test_y",fmt="%.10g")
print("Three saved prediction vectors invariant to permuted outer labels.")
