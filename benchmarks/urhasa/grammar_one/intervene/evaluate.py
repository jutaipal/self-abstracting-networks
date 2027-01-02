"""Held-out integers for executable programs. Run after locking the policy."""
from itertools import combinations
from collections import Counter
import numpy as np
from fit import save
from .device import execute,ground,scale,MODES
from .discover import OUT,read,reader


def challenges():
    # Enumerate possible physical changes independently of the planner.
    valid=set(ground())
    points=[]
    for x in sorted(valid):
        points.append((x,x))
        for i,j in combinations(range(20),2):
            y=x^(1<<i)^(1<<j)
            if y in valid:
                points.append((x,y))
    return np.array(points)


def ledgers(seed,words,points):
    # Apply actual composed pulses to an independent register implementation.
    flags=[]
    for i,w in enumerate(words):
        token,row=execute(int(seed),w)
        assert i==token
        flags.append(row)
    disabled=np.array(flags,dtype=bool)
    x,y=(v[:,None]>>np.arange(20)&1 for v in points.T)
    # Generate numerical response indices for every test, including those a
    # policy will never see. These permit complete independent certification.
    q=np.arange(20)
    readable=~disabled[:,q//5]&~np.column_stack([np.zeros(len(words),bool),disabled[:,:4]])[:,q%5]
    active=disabled[:,:4].sum(1)
    for mode,release in enumerate([active>0,(active==0)&disabled[:,4],np.zeros(len(words),bool)]):
        values=np.where(release[None,:,None],x[:,None,:],y[:,None,:])
        yield mode,values*readable[None,:,:]


def blind_run(panel,arm,words,design,acquired,home,observe):
    y=sum(observe(home,q)<<q for q in range(20))
    p=design[str(y)]
    if arm.startswith('search_'):
        record=acquired[panel+'_'+str(p['fold'])]['runs'][arm[7:]]
        tests=[record['picks'][i] for i in p['pairs']]
    elif arm=='compact':
        tests=p.get('compact',[])
    else:
        tests=p.get('order',{}).get(arm,[])
    steps=[]
    for t in tests:
        if t is None:
            continue
        s,q=t
        steps.append(20*s+q)
        if observe(s,q)!=(y>>q&1):
            return y,1,steps
    verdict=0 if len(steps)==len(p['pairs']) else -1
    return y,verdict,steps


def metrics(points,out,paths,words):
    changed=points[:,0]!=points[:,1]
    a=np.array(out)
    n=np.array(list(map(len,paths)))
    settings=[len({z//20 for z in path}) for path in paths]
    pulses=[sum(len(words[z//20]) for z in path) for path in paths]
    return dict(detected=int((a[changed]==1).sum()),false_alarms=int((a[~changed]==1).sum()),
                missed=int((a[changed]==0).sum()),abstain=int((a<0).sum()),
                abstain_changed=int((a[changed]<0).sum()),worst=int(n.max()),mean=float(n.mean()),
                positives=float(n[changed].mean()),max_settings=max(settings),
                mean_buttons=float(np.mean(pulses)),max_buttons=max(pulses))


def run():
    points=challenges()
    plans=read('plans')
    search=read('search')['devices']
    panels=read('interfaces')
    programs=read('programs')
    fits=read('fits')
    raw={'points':points}
    reports={}
    arms=['off','on','compact','search_off','search_on','search_short',
          'search_pooled','search_related','search_single']
    for bank,r in sorted(fits.items()):
        if bank=='87101':
            continue
        sensor=reader(r['fit'])
        scale_table=scale(int(bank),r)
        raw[bank+'_sensor']=scale_table
        readings=np.array([[sensor(j,z) for z in v] for j,v in enumerate(scale_table)])
        assert np.array_equal(readings,np.tile([0,1],(20,1)))
        for seed,panel in panels.items():
            words=programs[seed]['words']
            home=panel['home']
            cubes=dict(ledgers(seed,words,points))
            for reg,label in enumerate((*MODES,'shift')):
                key=seed+'_'+str(reg)
                use=seed+'_'+str(reg if label!='shift' else 0)
                cube=cubes[reg if label!='shift' else 2]
                if label!='shift':
                    # Raw integer at (challenge,state,q) = sensor[q,index].
                    raw[bank+'_'+key]=np.packbits(cube.astype(np.uint8),axis=-1)
                output={}
                for arm in arms:
                    paths=[]
                    out=[]
                    for i,(origin,shown) in enumerate(points):
                        def sense(s,q):
                            return sensor(q,scale_table[q,cube[i,s,q]])
                        y,decision,path=blind_run(use,arm,words,plans[use],search,home,sense)
                        assert y==shown
                        out.append(decision)
                        paths.append(path)
                    output[arm]=dict(stats=metrics(points,out,paths,words),
                                     verdict=out,paths=paths)
                if key in reports:
                    assert reports[key]==output
                else:
                    reports[key]=output
                    if seed==min(panels):
                        print(label,output['on']['stats'],'compact settings',
                              output['compact']['stats']['max_settings'],flush=True)
    np.savez_compressed(OUT/'targets.npz',**raw)
    save(OUT/'evaluation.json',reports)
    print('depths',Counter(p['depth'] for p in plans[min(plans)].values()))


if __name__=='__main__':
    run()
