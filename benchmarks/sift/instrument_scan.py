"""Native signal diagnostics. Only numeric arrays reach the search functions."""
import csv
import io
import numpy as np


def peaks(y,radius=4,limit=100):
    floor=np.median(y)
    cutoff=floor+6*np.median(np.abs(y-floor))
    idx=np.flatnonzero((y>cutoff)&(y>np.roll(y,1))&(y>=np.roll(y,-1)))
    mask=np.ones(len(y),bool)
    mask[:radius]=mask[-radius:]=False
    out=[]
    for i in idx[np.argsort(-y[idx])]:
        if mask[i]:
            out.append(int(i))
            mask[i-radius:i+radius+1]=False
            if len(out)==limit:
                break
    return out


def weak_lines(first,second,seed,margin=2):
    a,b=peaks(first),peaks(second)
    weak=[i for i in a if first[i]<.1*first[a[0]]]
    n=len(first)
    marker=np.zeros(n,bool)
    for j in b:
        marker[max(0,j-margin):j+margin+1]=True
    matches=[i for i in weak if marker[i]]
    offsets=np.random.default_rng(seed).integers(2*margin+1,n-2*margin,255)
    counts=marker[(np.array(weak,dtype=int)[:,None]+offsets)%n].sum(0)
    return dict(n=n,peaks_a=a,peaks_b=b,weak=weak,matched=matches,
                matched_fraction=len(matches)/len(weak) if weak else None,
                shifted_counts=counts.tolist(),shift_tail=float((1+sum(counts>=len(matches)))/256))


def nmr(x,seed):
    # Fixed guard for receiver transients. Use disjoint early and late windows.
    y=x[128:]
    n=len(y)//2
    w=np.hanning(n)
    amps=[np.abs(np.fft.fftshift(np.fft.fft(w*(z-z.mean())))) for z in (y[:n],y[-n:])]
    return weak_lines(*amps,seed)


def profile(y,seed):
    # Interleaved bins test stability to resampling. Both views share one acquisition.
    a=y[:2*(len(y)//2)].reshape(-1,2)
    w=np.hanning(201)
    z=[np.convolve(x-np.convolve(x,w/w.sum(),mode='same'),[.25,.5,.25],mode='same')
       for x in a.T]
    return weak_lines(*z,seed)


def fragments(source,confirmation):
    # A laboratory supplies several collision settings. Count each laboratory only once.
    a,b=source
    def occurs(x,t):
        return bool(np.any(np.abs(t[:,0]-x)<=.002))
    weak=[float(x) for x,y in a if y<.05*a[:,1].max() and occurs(x,b)]
    support=[sum(occurs(x,c) for c in confirmation) for x in weak]
    return dict(discovery_records=2,confirmation_records=len(confirmation),weak_mz=weak,
                support_counts=support,matched=[x for x,k in zip(weak,support) if k>=2])


def read_fragments(raw):
    text=raw.decode().split('PK$PEAK:',1)[1].splitlines()[1:]
    a=np.array([[float(q) for q in t.split()[:2]] for t in text if t.strip() and t!='//'])
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():
        raise ValueError('fragment list')
    return a


def events(raw):
    # Ignore the supplied invariant mass. Sum four-momenta from the event table.
    a=np.loadtxt(io.BytesIO(raw),delimiter=',',skiprows=1,
                 usecols=(0,1,3,4,5,6,10,12,13,14,15,19))
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError('event data')
    k=a[:,0].astype(np.int64)*10**10+a[:,1].astype(np.int64)
    if len(np.unique(k))!=len(k):
        raise ValueError('repeated event')
    v=a[:,2:6]+a[:,7:11]
    m=v[:,0]**2-(v[:,1:]**2).sum(axis=1)
    keep=(a[:,6]*a[:,11]<0)&(m>0)
    return a[keep,0].astype(int),np.sqrt(m[keep]),k[keep]


def collision_scan(runs,mass,step):
    groups=np.unique(runs)
    part=np.isin(runs,groups[::2])
    # Fixed bin widths by file resolution. Smooth counts and compare the two sides.
    edges=np.arange(0,151,step)
    halves=[np.histogram(mass[keep],edges)[0] for keep in (part,~part)]
    scores=[]
    for h in halves:
        k=np.ones(5)
        central=np.convolve(h,k,mode='same')
        sides=(np.roll(central,7)+np.roll(central,-7))/2
        z=(central-sides)/np.sqrt(1+central+sides/2)
        z[:10]=z[-10:]=0
        scores.append(z)
    x,y=scores
    ranking=[]
    for i in np.argsort(-x):
        if x[i]<3 or len(ranking)==12:
            break
        if all(abs(i-r['bin'])>=10 for r in ranking):
            ranking.append(dict(bin=int(i),mass_gev=float(edges[i]+step/2),
                discovery_score=float(x[i]),repeat_score=float(y[i])))
    modes=[float(edges[np.argmax(np.convolve(h,[1,2,1],mode='same'))]+step/2) for h in halves]
    return dict(runs=[groups[::2].tolist(),groups[1::2].tolist()],mode_gev=modes,
            accepted=len(mass),step=step,counts=[h.tolist() for h in halves],ranked=ranking)


def kepler(raw):
    # Fixed offsets are specific to this pinned FITS table. Verify layout and blob first.
    if (not raw.startswith(b'SIMPLE') or raw[5760:5768]!=b'XTENSION' or
        b'NAXIS1  =                  100' not in raw[5760:20160] or
        b'NAXIS2  =                14280' not in raw[5760:20160]):
        raise ValueError('layout differs')
    tab=np.frombuffer(raw,offset=20160,count=14280,dtype=np.dtype({
        'names':['time','cadence','flux','sky','corrected','flag'],
        'offsets':[0,12,16,24,32,40],
        'formats':['>f8','>i4','>f4','>f4','>f4','>i4'],'itemsize':100}))
    if not np.all(np.diff(tab['cadence'])==1) or not np.all(np.diff(tab['time'])>0):
        raise ValueError('cadence gap')
    return tab


def transit(time,flux,sky,good):
    # Discovery uses the first 65%. The withheld cadence window cannot tune the ephemeris.
    cut=int(.65*len(time))
    dt=np.median(np.diff(time[:cut]))
    valid=good[:cut]
    values=flux[:cut].astype(float)
    fill=np.median(values[valid])
    signal=np.where(valid,values,fill)
    width=max(3,int(.08/dt))
    local=np.convolve(signal,np.ones(width)/width,'same')
    spread=np.median(np.abs(local[width:-width]-fill))
    dips=[]
    for i in np.argsort(local):
        if i<width or i>=cut-width or not valid[i]:
            continue
        if fill-local[i]<max(4*spread,1e-12):
            break
        if all(abs(time[i]-time[j])>.30 for j in dips):
            dips.append(int(i))
            if len(dips)==8:
                break
    stamps=np.sort(time[dips])
    result=dict(cut=cut,eligible=int(good.sum()),dips_days=stamps.tolist(),period_days=None)
    if len(stamps)<2:
        return result
    period=float(np.median(np.diff(stamps)))
    phase=(time[cut:]-stamps[0]+period/2)%period-period/2
    def contrast(ch,center):
        v=ch[cut:][good[cut:]]
        d=np.abs(((phase[good[cut:]]-center+period/2)%period)-period/2)
        inside=v[d<.05]
        outside=v[(d>.10)&(d<.23)]
        if min(len(inside),len(outside))<20:
            return None
        return float(np.median(outside)-np.median(inside))
    observed=contrast(flux,0.)
    shifted=[contrast(flux,k*period/128) for k in range(1,128)]
    controls=[q for q in shifted if q is not None]
    result.update(period_days=period,held_drop=observed,background_drop=contrast(sky,0.),
                  phase_controls=shifted,phase_tail=None if observed is None else
                  (1+sum(q>=observed for q in controls))/(1+len(controls)))
    return result
