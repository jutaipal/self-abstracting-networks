"""Exercise a real checkpoint using a synthetic stop between epochs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch,sys
from data import Panel
import fit

def test(src):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=Panel(src,59)
    x,y,_=p.sample(16,1,'base')
    v,rv,_=p.sample(8,2,'base')
    args=('I',dict(batch=8,epochs=2),x,y,v,rv,torch.tensor(p.filters),59,'late',False,lambda *a:None)
    with TemporaryDirectory() as root:
        d=Path(root)/'ref'
        d.mkdir()
        predict,b,ref=fit.train(d,*args)
        testpred=predict(v)[0]
        d=Path(root)/'interrupted'
        d.mkdir()
        save=fit.atomic
        class Stop(Exception):pass
        def stop(path,writer):
            save(path,writer)
            raise Stop
        fit.atomic=stop
        try:fit.train(d,*args)
        except Stop:pass
        else:raise AssertionError('no checkpoint')
        finally:fit.atomic=save
        restored,b2,r=fit.train(d,*args)
        np.testing.assert_array_equal(testpred,restored(v)[0])
        np.testing.assert_array_equal(b,b2)
        assert ref['history']==r['history']
    print('PASS exact CPU replay from one completed epoch, method I')
if __name__=='__main__':test(sys.argv[1])
