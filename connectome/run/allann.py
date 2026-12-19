from mine import *
import time
todo={(a,i) for i in range(8101,8107) for a in ['worm','fly']}
start=time.time()
while todo:
    for a,i in sorted(todo):
        f=Path('models/%s%d.npz'%(a,i))
        if f.exists() and time.time()-f.stat().st_mtime>1:
            ann(a,i)
            todo.remove((a,i))
    if todo:
        if time.time()-start>1200:raise RuntimeError(todo)
        time.sleep(2)
