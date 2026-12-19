"""Build a static threshold -> ReLU -> linear circuit. No neuron or ID table at inference."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import deep
import recover
from joint import adaptive
from recording import sharpen


@dataclass
class Circuit:
    directions: np.ndarray
    thresholds: np.ndarray
    clauses: np.ndarray
    intercept_and_weights: np.ndarray

    def __call__(self,x):
        bits = x@self.directions > self.thresholds
        return recover.compiled(bits,self.clauses,self.intercept_and_weights)


def compile_rules(x,changes,first_weights,responses,seed,rounds=3):
    """changes shape (views, states, inputs) contains paired, changed inputs, not deltas."""
    mat,center,_ = recover.factors(x,first_weights,'paired',seed,changes)
    mat = sharpen(x,mat,center,rounds)
    nodes,coef = adaptive((x-center)@mat>0,responses)
    keep = (nodes!=2).any(0)
    return Circuit(mat[:,keep],center@mat[:,keep],nodes[:,keep],coef)


def example():
    seed = 10281
    x,clean,(a,t,eff) = recover.trial.task(seed,5,'dense')
    rng = np.random.default_rng(seed+516)
    y = clean+.5*rng.normal(size=len(x))
    xt = np.vstack([a+rng.permutation(t) for _ in range(8)])
    eff = np.tile(eff,(8,1))
    swaps = np.stack([x-t+rng.permutation(t) for _ in range(2)])
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pred = deep.forward(x,net)[1]
    circuit = compile_rules(x,swaps[:2],net[0][0],pred,seed)
    return circuit,xt,eff,deep.forward(xt,net)[1]


def demo():
    circuit,xt,eff,raw = example()
    print(circuit.directions.shape[1],'thresholds,',len(circuit.clauses),'conjunctions')
    for rule,value in zip(circuit.clauses,circuit.intercept_and_weights[1:]):
        print(''.join('*' if v==2 else str(v) for v in rule),round(value,5))
    print('Intercept',round(circuit.intercept_and_weights[0],5))
    print('Raw test',deep.metrics(raw,eff))
    print('Compiled test',deep.metrics(circuit(xt),eff))
    out = Path(__file__).with_name('example_circuit.npz')
    np.savez_compressed(out,**vars(circuit))
    with np.load(out,allow_pickle=False) as stored:
        np.testing.assert_allclose(Circuit(**stored)(xt),circuit(xt))


if __name__=='__main__':
    demo()
