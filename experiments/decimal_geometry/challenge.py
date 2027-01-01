"""Post-pilot falsification. Generate probes and smooth rivals that hide from old probes."""
from collections import Counter
from fractions import Fraction as F
from math import gcd, prod
from pathlib import Path
import json
from san.hasa.finitist_graph_mdl import FiniteAmbiguityResolver

OUT = Path(__file__).resolve().parent
SCALE = 10_000


def harmonics(v):
    """Rational cos(8 theta), sin(8 theta) from a primitive integer direction."""
    a,b = v
    den = (a*a+b*b)**4
    for _ in range(3):
        a,b = a*a-b*b,2*a*b
    assert a*a+b*b==den*den
    return F(a,den),F(b,den)


def squared(model, v):
    x,y = v
    if model[0]==0:
        _,h,k = model
        return F(x*x+2*h*x*y+k*y*y)
    sign = model[0]
    m = (len(model)-1)//2
    zeros = [F(model[i],model[i+1]) for i in range(1,len(model),2)]
    c,s = harmonics(v)
    eps = F(sign,2**(m+1)*(1+32*(m+1)**2))
    r2 = 1+eps*s*prod(c-q for q in zeros)
    return F(x*x+y*y)/r2


def directions(limit):
    # Include the old probes first. Positive x breaks rotation/reflection ties.
    yield (1,0)
    yield (0,1)
    for shell in range(2,limit+1):
        for y in range(1,shell):
            x = shell-y
            if gcd(x,y)==1:
                yield (x,y)
                yield (x,-y)


def measure(model,v):
    return round(squared(model,v)*SCALE)


def run_menu(models, menu):
    # All models here are conditioned on the same diagonal and crossing time.
    r = FiniteAmbiguityResolver(lambda m: 1,models)
    probes = {str(v):(lambda m,v=v:measure(m,v)) for v in menu}
    traces = [r.resolve_with_discriminating_probes(m,probes,max_probes=1) for m in models]
    names = {tuple(tr.probes_used) for tr in traces}
    assert len(names)==1
    choice = next(iter(names))
    worst = {str(v):max(Counter(measure(m,v) for m in models).values()) for v in menu}
    optimum = min(worst.values())
    assert max(t.final_ambiguity_size for t in traces)==optimum
    assert not choice or worst[choice[0]]==optimum
    return dict(choice=choice, worst_bucket=optimum, by_probe=worst,
                histories=[tr.size_history for tr in traces],
                fully_resolved=sum(tr.resolved_uniquely for tr in traces))


def main():
    pilot = json.loads((OUT/"results.json").read_text())
    base = [(0,*pair) for pair in pilot["geometry"]["both"]]
    assert set(base)=={(0,0,1),(0,-2,5)}
    old = list(directions(2))
    menu = list(directions(8))
    hidden = []
    results = []
    for step in range(3):
        token = tuple(z for c in hidden for z in (c.numerator,c.denominator))
        models = base+[(sign,*token) for sign in (-1,1)]
        assert all(squared(m,(1,1))==2 and squared(m,(1,0))==1 for m in models)
        for m in models[2:]:
            assert all(squared(m,v)==squared((0,0,1),v) for v in old)
        fixed = run_menu(models,old)
        expanded = run_menu(models,menu)
        assert fixed["worst_bucket"]==3 and expanded["worst_bucket"]==1
        chosen = next(v for v in menu if str(v)==expanded["choice"][0])
        results.append(dict(zero_cosines=list(map(str,hidden)),models=models,old=fixed,
                       expanded=expanded,chosen=chosen,exact_squared=[str(squared(m,chosen)) for m in models],
                       measured=[measure(m,chosen) for m in models]))
        hidden.append(harmonics(chosen)[0])
        old.append(chosen)
    out = dict(squared_length_resolution="1/10000",rounds=results)
    (OUT/"challenge.json").write_text(json.dumps(out,indent=2)+"\n")
    for t in results:
        print(t["chosen"],t["measured"],t["old"]["worst_bucket"],t["expanded"]["worst_bucket"])


if __name__=="__main__":
    main()
