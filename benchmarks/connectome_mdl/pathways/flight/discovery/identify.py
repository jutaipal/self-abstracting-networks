"""Counterexample to identifying sensory/wing coordinates from body recordings."""
import numpy as np
from inputs import save
from pathlib import Path
import sys
def run(dest):
    with np.load(dest/'prior.npz') as z:A=z['A'];G=z['G']
    M=A@G
    rng=np.random.default_rng(270503)
    v=rng.normal(size=(64,6))
    right=np.linalg.pinv(M)
    assert np.linalg.matrix_rank(M)==6
    # Map the very same arbitrary six channels to two incompatible sensory histories.
    # With eight motors and six outputs, additional input patterns can even change
    # motor drive, not just the input codes.
    _,_,V=np.linalg.svd(A,full_matrices=True)
    n=V[6:]
    assert np.linalg.matrix_rank(G)==8
    motor=rng.standard_normal((len(v),2))@n
    x=v@right.T
    dx=motor@np.linalg.pinv(G).T
    out=dict(seed=270503,graph_rank=np.linalg.matrix_rank(G),combined_rank=np.linalg.matrix_rank(M),
        inputs=G.shape[1],singular_values=np.linalg.svd(M,compute_uv=False),
        first_error=abs(x@M.T-v).max(),second_error=abs((x+dx)@M.T-v).max(),
        input_difference=np.linalg.norm(dx),motor_difference=np.linalg.norm(dx@G.T),
        control_error=abs(motor-dx@G.T).max())
    assert out['motor_difference']>1 and max(out['first_error'],out['second_error'],out['control_error'])<1e-10
    save(dest/'identification.json',out);print(out)
if __name__=='__main__':run(Path(sys.argv[1]))
