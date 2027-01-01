"""Check fold isolation, panel rankings, pseudobulk bookkeeping and vehicle drift."""
from pathlib import Path
import json,sys
import numpy as np
from fit import M,Z,compounds,DOSE,TIME
from score import observed

def audit(freeze,out):
    assert (M.all_umi==M.reported_umi).all() and len(M)==756
    treated=M[M.dose>0]
    assert (treated.wells==1).all() and (treated.groupby('treatment').size()==16).all()
    assert not M.duplicated(['treatment','time_point','dose','replicate']).any()
    umi=Z["umi"].astype(float)
    idx={}
    for r in (1,2):
        veh=(M.dose==0)&(M.replicate=='rep'+str(r))
        for t in (24,72,0):
            a=veh if not t else veh&(M.time_point==t)
            if t:
                idx[r,t]=np.flatnonzero(a).item()
            expected=np.argsort(-umi[a].sum(axis=0),kind='stable')[:256]
            np.testing.assert_array_equal(expected,Z[f'p{r}_{t}'])
    # For this diagnostic only, use the two-time rep1 vehicle panel.
    V=np.log2(1+10000*umi[:,Z['p1_0']]/M.human_umi.to_numpy()[:,None])
    change=[V[idx[r,72]]-V[idx[r,24]] for r in (1,2)]
    rms=lambda x:float(np.sqrt(np.mean(x**2)))
    n=0
    for mode,m in [('log',20),('log',5),('detection',20)]:
        frozen=json.loads((freeze/f'{mode}{m}.json').read_text())
        ids=frozen['compounds']
        assert ids==compounds(m)
        assert len(frozen['folds'])==28
        for f in frozen['folds']:
            r,h,k,v=f["rep"],f["hold"],f["k"],f["visit"]
            a,b=f['train'],f['test']
            assert v==(96-h if h else 0)
            assert a==[j for j in range(8) if TIME[j]!=h and DOSE[j]!=k]
            assert b==[j for j in range(8) if (not h or TIME[j]==h) and (k<0 or DOSE[j]==k)]
            assert not set(a)&set(b)
            # Test direct scoring against a separate lookup on the target replicate.
            rows=M[M.replicate=='rep'+str(3-r)]
            col=Z[f'p{r}_{v}']
            flat=[]
            for j in b:
                # Sort the second lookup by compound identifiers, independent of row order.
                block=rows[(rows.time_point==TIME[j])&(rows.dose==10**(1+int(DOSE[j])))]
                order=block.reset_index().set_index("treatment").loc[ids]["index"].to_numpy()
                assert set(order).isdisjoint(M.index[M.replicate=="rep"+str(r)])
                def y(ix):
                    if mode=='log':
                        return np.log2(1.+10000.*umi[ix][:,col]/M.human_umi.to_numpy()[ix,None])
                    return Z["detect"][ix][:,col]/M.n.to_numpy()[ix,None]
                flat.append(y(order)-y([idx[3-r,int(TIME[j])]]))
            np.testing.assert_array_equal(np.stack(flat,axis=1),observed(ids,r,v,mode,b))
            n+=1
        fold=np.random.default_rng(37193).permutation(len(ids))%5
        assert len(frozen['trace'])==40
        for e in frozen['trace']:
            assert np.flatnonzero(fold==e['fold']).tolist()==e['target_indices']
    report=dict(outer_splits=n,vehicle_cells=int(M[M.dose==0].n.sum()),
                treated_cells={m:int(treated[treated.treatment.isin(compounds(m))].n.sum()) for m in [1,5,20]},
                vehicle_72_minus_24_rms=[rms(c) for c in change],
                vehicle_change_crossproduct=float(np.mean(change[0]*change[1])),
                vehicle_change_cosine=float(np.mean(change[0]*change[1])/(rms(change[0])*rms(change[1]))))
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=="__main__":
    audit(*map(Path,sys.argv[1:3]))
