"""Replay one complete H-ASA excursion using just NumPy and the saved literal model."""
from pathlib import Path
from hashlib import sha256
import numpy as np

from san.hasa import HASAOrchestrator, MissionSpec
from san.hasa.edge_program import read_program
from san.hasa.weighted_translation import WeightedTranslationWorker


def demo():
    path = Path(__file__).resolve().parent / "results"
    code = (path / "stage0.bin").read_bytes()
    original = read_program(code).dense()
    rng = np.random.default_rng(981031)
    t,s,c = [rng.uniform(0,16,(n,len(original.weights[0]))) for n in (16,256,65536)]
    # Synthetic teacher scores only check the gate. No digit data are needed.
    yt,ys,yc = [original.logits(x)[:,0] for x in (t,s,c)]
    print("graph  math   graph bits  math bits   bytes  gate   program SHA-256 (prefix)")
    for g,m,i in [(1,1,0),(1,2,1),(1,2.5,2),(1,16,3),(16,1,0),(1,16,3),(1,1,0)]:
        worker = WeightedTranslationWorker(code,graph_weight=g,math_weight=m)
        h = HASAOrchestrator(MissionSpec("demo","reproduce first logit"),asa_worker=worker,
                             X_train=t,y_train=yt,X_screen=s,y_screen=ys,X_confirm=c,y_confirm=yc)
        ev, = h.run(max_cycles=1).evaluations
        r = worker.result
        code = r.blob
        if not ev.accepted:
            raise AssertionError(ev.rejection_reasons)
        # Reference files are used only after the proposal is frozen.
        if code != (path / f"stage{i}.bin").read_bytes():
            raise AssertionError(f"unexpected stage {i} bytes")
        program = read_program(code)
        if program.dense().logits(s).tobytes() != original.logits(s).tobytes():
            raise AssertionError("float32 logits changed")
        np.testing.assert_allclose(program.logits(s), original.logits(s), rtol=0, atol=2e-5)
        print(f"{g:5} {m:5} {r.graph_bits:12} {r.math_bits:10} {len(code):7}  pass   "
              f"{sha256(code).hexdigest()[:16]}",flush=True)
    print("PASS. Seven H-ASA dispatches. Both endpoints reproduced byte for byte.")


if __name__ == "__main__":
    demo()
