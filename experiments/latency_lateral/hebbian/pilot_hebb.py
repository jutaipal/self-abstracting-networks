"""Hebbian version: lateral weights follow activity correlations, never backprop. See PROTOCOL.md.
Derived from ../gradient_laterals/pilot.py. All arms x seeds are trained as one batch.
Two factors (M items each, hidden groups G). Output depends on group pair ('shared'),
on private item effects ('private'), or on a whole-table permutation ('perm').
Two routes: wide direct (x->H->y) and shared bottleneck (x->Z->S->y). Leaky units.
Usage: pilot_hebb.py TASK SEED0 NSEEDS STEPS LAMBDA ALPHA OUT"""
import sys, itertools, csv, torch
task,s0,ns,steps,lam,alpha,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]),sys.argv[7]
torch.set_num_threads(2)
M,G,Y,H,Z,S,T,LEAK,NOISE,FRAC=16,4,8,64,6,24,8,.5,.3,.5
LAT=sys.argv[8].split(',') if len(sys.argv)>8 else ['none','hebb','hebb_shuf','signed','signed_shuf','anti','anti_shuf','excite']
arms=[(l,t,w) for l in LAT for t in ('early',) for w in (0,1)]
runs=[(a,s) for a in arms for s in range(s0,s0+ns)]; R=len(runs)
def data(s):
    g=torch.Generator().manual_seed(s); ga=torch.randperm(M,generator=g)%G; gb=torch.randperm(M,generator=g)%G
    a,b=[v.flatten() for v in torch.meshgrid(torch.arange(M),torch.arange(M),indexing='ij')]
    if task=='private': f=(torch.randn(M,Y,generator=g)[a]+torch.randn(M,Y,generator=g)[b])
    else: f=torch.randn(G,G,Y,generator=g)[ga[a],gb[b]]
    if task=='perm': f=f[torch.randperm(M*M,generator=g)]
    x=torch.cat([torch.eye(M)[a],torch.eye(M)[b]],1); p=torch.randperm(M*M,generator=g); n=int(FRAC*M*M); tr,te=p[:n],p[n:]
    mu,sd=f[tr].mean(0),f[tr].std(); f=(f-mu)/sd
    return x,f,tr,te,f+NOISE*torch.randn(f.shape,generator=g),ga,gb
D={s:data(s) for s in range(s0,s0+ns)}
def init(shape,k,scale): # identical init across arms of one seed
    return torch.stack([torch.randn(shape,generator=torch.Generator().manual_seed(100000+100*s+k))*scale for _,s in runs]).requires_grad_()
I=2*M
P=dict(Wh=init((H,I),0,.1),Wz=init((Z,I),1,.1),Ws=init((S,Z),2,.4),Vh=init((Y,H),3,.05),Vs=init((Y,S),4,.1),
 bh=init((H,1),5,.05),bz=init((Z,1),6,.05),bs=init((S,1),7,.05),c=init((Y,1),8,0.))
def fixed(n,k):
    o=[];off=1-torch.eye(n)
    d=(torch.arange(n)[:,None]-torch.arange(n)[None]).abs(); d=torch.minimum(d,n-d).float()
    hat=(d<=max(1,n//12)).float()*off; far=off-hat; hat=hat/hat.sum(1,keepdim=True)/2-far/far.sum(1,keepdim=True)/2
    for (l,_,_),s in runs:
        L=torch.zeros(n,n)
        if l=='inhibit': L=-off/(n-1)
        if l=='excite': L=off/(n-1)
        if l=='hat': L=hat
        if l=='random': L=torch.randn(n,n,generator=torch.Generator().manual_seed(900000+10*s+k)).sign()*off/(n-1)
        o.append(alpha*L)
    return torch.stack(o)
F={n:fixed(n,k) for k,n in enumerate((H,Z,S))}
sel=lambda *k: torch.tensor([float(a[0] in k) for a,_ in runs])[:,None,None]
POS,SGN,ANT=sel('hebb','hebb_shuf'),sel('signed','signed_shuf'),sel('anti','anti_shuf')
PERM={n:torch.stack([torch.randperm(n,generator=torch.Generator().manual_seed(700000+10*s+k)) if a[0].endswith('_shuf') else torch.arange(n) for a,s in runs]) for k,n in enumerate((H,Z,S))}
COV={n:torch.zeros(R,n,n) for n in (H,Z,S)}; LAT_NOW={n:F[n].clone() for n in (H,Z,S)}
@torch.no_grad()
def hebb(n,a): # local rule: running covariance of settled activity -> bounded lateral weights
    a=a-a.mean(2,keepdim=True); COV[n].mul_(.95).add_(.05*(a@a.transpose(1,2))/a.shape[2])
    sd=torch.diagonal(COV[n],dim1=1,dim2=2).clamp_min(1e-8).sqrt(); c=COV[n]/sd[:,:,None]/sd[:,None,:]*(1-torch.eye(n))
    p=c.clamp_min(0); g=POS*p+SGN*c-ANT*p; L=alpha*g/g.abs().sum(2,keepdim=True).clamp_min(1)
    q=PERM[n]; L=L.gather(1,q[:,:,None].expand(-1,-1,n)).gather(2,q[:,None,:].expand(-1,n,-1))
    LAT_NOW[n]=F[n]+L
early=torch.tensor([float(a[1]!='final') for a,_ in runs]); rev=torch.tensor([float(a[1]=='reversed') for a,_ in runs])[:,None,None]; wire=torch.tensor([float(a[2]) for a,_ in runs])
def forward(x):
    n=x.shape[2]; Lh,Lz,Ls=LAT_NOW[H],LAT_NOW[Z],LAT_NOW[S]; h=x.new_zeros(R,H,n);z=x.new_zeros(R,Z,n);s=x.new_zeros(R,S,n)
    dh=P['Wh']@x+P['bh'];dz=P['Wz']@x+P['bz'];ys=[];hs=[h]
    for t in range(T):
        h1=(1-LEAK)*h+LEAK*torch.relu(dh+Lh@h); z1=(1-LEAK)*z+LEAK*torch.relu(dz+Lz@z); s1=(1-LEAK)*s+LEAK*torch.relu(P['Ws']@z+P['bs']+Ls@s)
        h,z,s=h1,z1,s1; hs.append(h); hd=(1-rev)*h+rev*hs[max(0,t+1-4)]
        ys.append(P['Vh']@hd+P['Vs']@s+P['c'])
    return torch.stack(ys,1),h,z,s
X=torch.stack([D[s][0][D[s][2]].T for _,s in runs]);N=torch.stack([D[s][4][D[s][2]].T for _,s in runs])
XA=torch.stack([D[s][0].T for _,s in runs]);FA=torch.stack([D[s][1] for _,s in runs]);TE=torch.stack([D[s][3] for _,s in runs])
def test():
    y,h,z,_=forward(XA); y=y[:,-1].transpose(1,2); ix=TE[...,None].expand(-1,-1,Y)
    return ((y.gather(1,ix)-FA.gather(1,ix))**2).mean((1,2)),h,z,y
opt=torch.optim.Adam(P.values(),lr=.004); THR=(.2,.1); best={k:[None]*R for k in THR}; curve=[]
for i in range(steps+1):
    y,ah,az,as_=forward(X); e=((y-N[:,None])**2).mean((2,3)); fin=e[:,-1]
    if i%20==0 or (i%2==0 and i<=600):
        with torch.no_grad(): te=test()[0]
        curve.append(te)
        for k in THR:
            for r in range(R):
                if best[k][r] is None and fin[r]<=k:
                    u=((pf[r]-k)/(pf[r]-fin[r])).item() if i else 0.
                    best[k][r]=(pi+u*(i-pi),(pt[r]+u*(te[r]-pt[r])).item())
        pf,pt,pi=fin.detach().clone(),te,i
    if i==steps: break
    l1=sum(P[k].abs().sum((1,2)) for k in ('Wh','Wz','Ws','Vh','Vs'))
    loss=(early*e.mean(1)+(1-early)*fin+lam*wire*l1).sum(); opt.zero_grad(); loss.backward(); opt.step(); hebb(H,ah.detach()); hebb(Z,az.detach()); hebb(S,as_.detach())
with torch.no_grad():
    te,h,z,yall=test(); C=torch.stack(curve)
    def shareidx(h,r,s):  # between-group fraction of item-tuning variance; chance = (G-1)/(M-1)=.2
        q=h[r].T.reshape(M,M,-1); v=[]
        for tune,g in ((q.mean(1),D[s][5]),(q.mean(0),D[s][6])):
            c=tune-tune.mean(0); b=torch.stack([c[g==j].mean(0) for j in range(G)])[g]; v.append((b**2).sum()/(c**2).sum().clamp_min(1e-9))
        return (sum(v)/2).item()
    with open(out,'w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow('task seed lateral latency wiring lam alpha step20 test20 step10 test10 train_end test_end test_best share_h share_z edges direct_frac latsum_h latsum_z'.split())
        for r,((l,t,wi),s) in enumerate(runs):
            ed=sum((P[k][r].abs()>.02).sum().item() for k in ('Wh','Wz','Ws','Vh','Vs')); dv=(P['Vh'][r]@h[r]).var(1).sum(); sv=yall[r].var(0).sum()
            b2,b1=[best[k][r] or ('NA','NA') for k in THR]
            w.writerow([task,s,l,t,wi,lam,alpha,*b2,*b1,fin[r].item(),te[r].item(),C[:,r].min().item(),shareidx(h,r,s),shareidx(z,r,s),ed,(dv/sv).item(),LAT_NOW[H][r].abs().sum(1).mean().item(),LAT_NOW[Z][r].abs().sum(1).mean().item()])
