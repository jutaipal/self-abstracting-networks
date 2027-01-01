"""Train using the three-operation file only. No target measurements."""
import sys
from fit import save
from .panels import example,measurements
from .learn import fit,response_table,OUT
from .blind import read,complete,empirical,proj,permutations

if __name__=='__main__':
    train,abc,rules=example(3)
    record=fit(*train)
    raw=measurements(abc,record['tests'])
    panels=read(raw,record['tests'],response_table())
    result,sizes=complete(panels,4)
    remove={proj(panels[0],ix) for ix in permutations(range(3))}
    reduced,counts=complete([p for p in panels if p not in remove],4)
    print('training',len(panels),'candidates',sizes,'drop orbit',len(remove),counts,flush=True)
    if len(result)>127:
        raise ValueError('full family exceeds verifier word size')
    inferred=empirical(result,sys.argv[1])
    save(OUT/'blind.json',dict(fit=record,observations=raw,counts=sizes,removed=len(remove),
         ablated_counts=counts,panels=result,learned=inferred))
    print(inferred['actions'],inferred['proof'])
