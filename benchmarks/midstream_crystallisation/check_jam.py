"""Small integration checks, including paired nuisance controls and archived replays."""
import ast
import math
import sys
from typing import List
from jam_confirm import *


def check_schedule(path):
    # Load only the schedule function from the reference experiment, no GPU or training code.
    source = ast.parse(Path(path).read_text())
    fn, = [n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='build_arm_schedule']
    env = dict(math=math,PI=math.pi,List=List)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),path,'exec'),env)
    for a,b in [('wave','out_of_phase_flow_wave'),('scalar','scalar_catapult_lr_wave')]:
        ref = env['build_arm_schedule'](b,DURATION,LR,p.L,0,0)
        np.testing.assert_allclose(rates(DURATION,a),[[x[k] for x in ref] for k in ('lr_enc','lr_dec')],rtol=1e-12)
        print(a,'matches the original schedule on both sides')


if __name__=='__main__':
    if len(sys.argv)>1:
        check_schedule(sys.argv[1])
    split = [set(range(i,i+n)) for i,n in [*PHASES.values(),(FIRST,N)]]
    assert len(set.union(*split))==sum(map(len,split))
    print('disjoint seed cohorts')
    for k in ('shared','scramble'):
        for seed,file,rows in [(87301,k,run((87301,k),True)),(FIRST,'confirm',replicate((FIRST,k)))]:
            with (OUT/(file+'.tsv')).open() as h:
                saved = [r for r in csv.reader(h,delimiter='\t') if r[:2]==[str(seed),k]]
            assert saved==[list(map(str,r)) for r in rows] and saved
            print('archived test-masked replay',seed,k)
        data,validation,report = world(87301,k)
        w,y,_ = data
        check,_ = validation
        test,_ = report
        assert np.all((w>0).astype(int)+check+test==1)
        state,sites,counts,residual,_ = checkpoint(data)
        for i in range(4):
            moved = sites[:,i]
            np.testing.assert_allclose(np.linalg.norm(moved),np.linalg.norm(state))
            np.testing.assert_allclose(predict(moved)[~CROSS],predict(state)[~CROSS],atol=1e-12)
        print('anchor and norm invariance',k)
    with (OUT/'confirm.tsv').open() as h:
        sel = {(r['seed'],r['arm']):int(r['site']) for r in csv.DictReader(h,delimiter='\t') if r['kind']=='shared'}
    pairs = [(j,sel[s,'residual']) for (s,a),j in sel.items() if a=='treatment' and j>=0]
    print('peak and residual agree',sum(x==y for x,y in pairs),'of',len(pairs))
