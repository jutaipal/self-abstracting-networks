"""Numerical illustration of learned counterexample families, not a proof."""
import numpy as np
from scipy.stats import norm, chi2

rng = np.random.default_rng(24017)
g = np.array([0, 1, 2, 0, 1, 0, 2, 1])
e = np.array([1, -1, 1, -1, 1, 1, -1, -1])
J = len(g)
alpha = .05
reps = 300
z = norm.ppf(1-alpha/(2*J))
print('m\trho\td\tgroup_correct\tshared_detect_correct\tunguided_power\tnull_any\tprivate_any\tshared_fit_alignment', flush=True)
for m in (256, 1024, 4096, 16384):
    rho, d = m**(-1/8), m**(-5/16)
    count = np.zeros(7)
    for _ in range(reps):
        b = rng.normal(0, 10, J)
        s = rng.choice([-1., 1.], (m, 3))
        w = b + rho*s[:,g]*e + rng.normal(size=(m,J))
        w -= w.mean(0)
        C = w.T@w/m
        A = np.abs(C)>rho*rho/2
        np.fill_diagonal(A, True)
        target = g[:,None]==g
        ok = np.array_equal(A,target) and np.all(np.sign(C[target])==(e[:,None]*e)[target])
        count[0] += ok
        # Recover connected components even when estimated edges are wrong.
        groups=[]; unseen=set(range(J))
        while unseen:
            comp={min(unseen)}; front=list(comp); unseen-=comp
            while front:
                j=front.pop()
                for k in list(unseen):
                    if A[j,k]: comp.add(k); unseen.remove(k); front.append(k)
            groups.append(sorted(comp))
        s = rng.choice([-1., 1.], (m,3))
        w = b + rho*s[:,g]*e + rng.normal(size=(m,J))
        ts=[]
        for group in groups:
            sign=np.sign(C[group[0],group]);sign[sign==0]=1
            t=w[:,group]@sign/len(group);t-=t.mean();t/=np.linalg.norm(t)
            ts.append(t)
        t=np.array(ts)
        k=int(rng.integers(3)); h=rng.normal(size=m)
        y=d*s[:,k]+h
        score=t@y; winner=int(np.argmax(np.abs(score)))
        right=all(g[j]==k for j in groups[winner]) and set(groups[winner])==set(np.where(g==k)[0])
        count[1]+=right and abs(score[winner])>z
        count[2]+=np.dot(y,y)>chi2.ppf(1-alpha,m) # unguided comparator gets baseline zero
        count[3]+=np.max(np.abs(t@h))>z
        count[4]+=np.max(np.abs(t@(h+d*rng.choice([-1.,1.],m))))>z
        if ok:
            j=next(j for j,v in enumerate(groups) if g[v[0]]==k)
            count[5]+=(t[j]@s[:,k])**2/m
            count[6]+=1
    print(m,rho,d,*(count[:5]/reps),count[5]/max(count[6],1),sep='\t',flush=True)
