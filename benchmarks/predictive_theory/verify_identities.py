#!/usr/bin/env python3
"""Exact symbolic checks of scalar identities used in the analytic proofs."""
import json
from pathlib import Path
import sympy as s
A,V,w,y1,y2,f,g,p,q,c,B,M,rho,sigma=s.symbols('A V w y1 y2 f g p q c B M rho sigma', real=True)
mean=(y1+y2)/2
claims={
 'shrinkage_complete_square': V*w*w+A*(1-w)**2-((A+V)*(w-A/(A+V))**2+A*V/(A+V)),
 'replicate_cross_risk': (y1-f)*(y2-f)-(mean-f)**2+(y1-y2)**2/4,
 'replicate_model_difference': (y1-f)*(y2-f)-(y1-g)*(y2-g)-((mean-f)**2-(mean-g)**2),
 'ap_adjacent_swap_probability': c*(p*(1-q)-q*(1-p))-c*(p-q),
 'block_mean_variance': (B*M*sigma**2+B*M*(M-1)*rho*sigma**2)/(B*M)**2-sigma**2*(1+(M-1)*rho)/(B*M),
}
out={}
for name,expr in claims.items():
 result=s.cancel(expr)
 assert result==0,(name,result)
 out[name]={'exact_symbolic_residual':str(result),'verified':True}
path=Path(__file__).resolve().parent/'formal_checks.json'
path.write_text(json.dumps(dict(backend=f'SymPy {s.__version__}',checks=out,
    domain_notes='Rational identities assume A+V != 0, B*M != 0 where denominators occur; inequalities and probabilistic assumptions proved separately in THEORY.md.'),indent=2)+'\n')
print(path)
