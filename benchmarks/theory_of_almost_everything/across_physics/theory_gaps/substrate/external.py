"""Run in a separate 3cc2a306 checkout with its san on PYTHONPATH. No fitting here."""
from pathlib import Path
import hashlib
import sys
import json
from importlib import import_module

root, data, out = [Path(a).resolve() for a in sys.argv[1:4]]
here = Path(__file__).resolve().parent
sources = root/'benchmarks/oblique_discovery'
sys.path[:0] = [str(sources),str(root)]
for file,digest in [
    ('pantheon_plus_sh0es.dat','1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8'),
    ('ame2020_mass.txt','e8599c6d7f724fac91934e59f1b9de8fb8f63e820f4b39456b790665ed2a3307')]:
    assert hashlib.sha256((data/file).read_bytes()).hexdigest()==digest
sim = import_module('run_compositional_universe_sim')
blue = import_module('run_decisive_experimental_blueprints')
fit = import_module('run_universe_model_ladder_fit')
sim.OUT_DIR = blue.OUT_DIR = out
sim.main()
blue.main()
fit.OBLIQUE_DIR = fit.ASTRO_DIR = data
d1 = fit.fit_domain1_cosmology()
d2 = fit.fit_domain2_nuclear()
fit.ASTRO_DIR = here
d3 = fit.fit_domain3_atomic_hi()
d4 = fit.fit_domain4_neutron_stars()
result = dict(domain1_cosmology_pantheon_plus=d1,domain2_nuclear_ame2020=d2,
              domain3_atomic_nist_HI=d3,domain4_neutron_stars_joint=d4)
(out/'ladder.json').write_text(json.dumps(result,indent=2)+'\n')
ref = json.loads((sources/'results/universe_model_ladder_fit_results.json').read_text())
for domain,values in result.items():
    for model in ('M0','M1','M2','M3'):
        for name,x in values[model].items():
            if name!='params':
                assert ref[domain][model][name]==x,(domain,model,name,x)
    print(domain,'all published scores agree', 'all parameters agree',values==ref[domain])
