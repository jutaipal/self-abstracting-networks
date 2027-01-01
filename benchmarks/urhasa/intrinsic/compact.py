from run import *
from san.hasa.urhasa.compiled_layer import dispatch,predict_mean,leaf,term,X,Q
from san.hasa.urhasa.intrinsic import Layer1
assert leaf(Q,0)==term('square',[leaf(X,0)],{})==term('pair_prod',[leaf(X,0)]*2,{})
x,parts,f,day=load(Path(sys.argv[1]))
bank=Layer1(x,parts[0])
clean=Layer1(x.copy(),parts[0])
for gas,unit in [('CO',.01),('NO2',.1),('NOx',.1)]:
    y=f[gas+'(GT)'].to_numpy(float)
    ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
    for seed in [6101,7207,8311]:
        d=json.loads(Path(f'trial/{gas}_{seed}_0.json').read_text())
        rows=d['rows']
        words=[]
        for r in rows[:8]:
            p,word=dispatch(bank,r['id'],y,ix[:4],day,r['seed'])
            assert p.n_candidates_searched==44
            pred=predict_mean(clean,word)
            np.testing.assert_allclose(pred,p.predictor_fn(bank.evaluate(VIEWS[r['id']])),atol=1e-10,rtol=1e-12)
            assert rice(y[ix[2]],pred[ix[2]],unit)==r['residual']
            assert rice(y[ix[4]],pred[ix[4]],unit)==r['test_bits']
            words.append(word)
        feasible=[i for i in range(8) if rows[i]['rmse']<=1.05*rows[0]['rmse']]
        k=min(feasible,key=lambda i:(len(words[i])+rows[i]['residual'],rows[i]['rmse'],rows[i]['id']))
        print(gas,seed,len(set(words)),list(map(len,words)),rows[k]['id'],rows[k]['accepted'],
              rows[k]['test'],rows[d['plans']['1.05_raw']]['test'],flush=True)
