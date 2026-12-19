"""Export the illustrated paths and a separate stand-alone two-gate replacement."""
import study
import deep
import mine
import track
import levels
import numpy as np


def demo():
    x,y,xt,_,events = study.data(19105,'weak')
    net = next(deep.train(x,y,deep.start(19105,x.shape[1]),(256,),.004))[1]
    _,chosen,info = mine.mine(net,mine.trace(x,net),2)
    unit = chosen['finite']
    beta = info['beta'][unit]
    test = mine.trace(xt,net)
    d,parts = mine.deletion(net,test,2,[unit],True)
    h = test[0][2][:,unit]
    rows = []
    for i in range(len(xt)):
        branches = {f'H4_{j}':v for j,v in enumerate(parts[i,0])}
        rows.append(dict(row=i,parent=int(events[i,0]),exception=int(events[i,1]),
                         source=h[i],lost=d[i,0],replacement=h[i]*beta,**branches))
    study.write('example_paths.tsv',rows)
    print('Hidden layer 3, zero-based unit',unit,'coefficient',beta)
    print('Fraction of squared deletion effect left',np.sum((h*beta-d[:,0])**2)/np.sum(d*d))

    # First strong-distraction seed in the last run. No example picked by test error.
    x,y,xt,truth,_ = track.inputs(19401,'strong')
    net = next(deep.train(x,y,deep.start(19401,x.shape[1]),(256,),.004))[1]
    rule = track.extract(x,mine.trace(x,net)[2],True)
    path = study.ROOT/'two_gates.npz'
    np.savez_compressed(path,directions=rule[0],thresholds=rule[1],weights=rule[2])
    with np.load(path,allow_pickle=False) as circuit:
        bits = xt@circuit['directions']>circuit['thresholds']
        result = circuit['weights'][0]+bits@circuit['weights'][1:]
    np.testing.assert_allclose(result,levels.predict(xt,rule)[0],atol=1.e-12)
    print('Saved thresholds',rule[1],'and coefficients',rule[2])
    print('Test MSE before and after',np.mean((mine.trace(xt,net)[2]-truth)**2),
          np.mean((result-truth)**2))


if __name__=='__main__':
    demo()
