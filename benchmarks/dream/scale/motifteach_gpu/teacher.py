"""Cross-position motif teaching, with stop-gradient selection.

For each orientation partition *informative* columns into complementary sets.
A gate on A may teach B, and vice versa. The sequence evidence and profile
correlation gate contain only A columns; the network's attribution at A can
still depend on B, so split_seq additionally omits the attribution gate.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

def dinuc_shuffle(x,rng):
    """Random Eulerian traversal: exactly preserve all directed dinucleotide
    counts and endpoints. Not guaranteed uniform over all distinct strings.
    Used only for the small training-only calibration/audit cohorts.
    """
    data=x.detach().cpu().numpy()
    out=np.empty_like(data)
    for k,row in enumerate(data):
        adj=[[] for _ in range(4)]
        for a,b in zip(row[:-1],row[1:]):adj[int(a)].append(int(b))
        for a in adj:rng.shuffle(a)
        stack=[int(row[0])];path=[]
        while stack:
            a=stack[-1]
            if adj[a]:stack.append(adj[a].pop())
            else:path.append(stack.pop())
        z=np.asarray(path[::-1],dtype=row.dtype)
        if len(z)!=len(row) or z[0]!=row[0] or z[-1]!=row[-1] or not np.array_equal(
            np.bincount(4*row[:-1]+row[1:],minlength=16),np.bincount(4*z[:-1]+z[1:],minlength=16)):
            raise RuntimeError('dinucleotide shuffle invariant failed')
        out[k]=z
    return torch.as_tensor(out,device=x.device,dtype=x.dtype)

def masks_from_bank(bank):
    if bank.ndim!=3 or bank.shape[1]!=4 or len(bank)%2:raise ValueError("expected 2M x 4 x W bank")
    m=len(bank)//2
    mask=(bank[:m].var(dim=1,unbiased=False)>.01)
    a=torch.zeros_like(mask)
    # Only 50 motifs; this is a one-off partition, no per-sequence Python loop.
    for j in range(m):a[j,torch.nonzero(mask[j],as_tuple=True)[0][::2]]=True
    b=mask&~a
    a=torch.cat([a,a.flip(1)]);b=torch.cat([b,b.flip(1)])
    full=a|b
    # Need >=3 columns on both sides for centred profile matching.
    valid=(a.sum(1)>=3)&(b.sum(1)>=3)
    return [full,a,b],valid

def profile_targets(x,bank):
    n,_,L=x.shape;m,_,W=bank.shape
    # (n,m,L,W), then gather start+offset. Same observed base profile as motifteach.
    base=torch.einsum('nbl,mbw->nmlw',x,bank)
    idx=torch.arange(W,device=x.device)[None,None,None,:]+torch.arange(L-W+1,device=x.device)[None,None,:,None]
    return torch.gather(base,2,idx.expand(n,m,L-W+1,W))

def masked_score(t,mask):
    return (t*mask[None,:,None,:]).sum(-1)

def masked_corr(t,a,mask):
    """Pearson r considering evidence columns only; a is (n,L)."""
    w=a.unfold(1,t.shape[-1],1)[:,None,:,:]
    z=mask[None,:,None,:].to(t.dtype)
    n=z.sum(-1,keepdim=True).clamp_min(1)
    u=(w-(w*z).sum(-1,keepdim=True)/n)*z
    v=(t-(t*z).sum(-1,keepdim=True)/n)*z
    return (u*v).sum(-1)/(u.norm(dim=-1)*v.norm(dim=-1)+1e-8)

def centered_unit(x,mask):
    mask=mask.to(x.dtype);v=(x-(x*mask).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True).clamp_min(1))*mask
    return v/(v.norm(dim=-1,keepdim=True).clamp_min(1e-6))

def conditioned(a,x,mean,sd):
    m=(x.detach()*mean).sum(1);s=(x.detach()*sd).sum(1)
    return (a-m)/s.clamp_min(1e-6)

def encode(x):
    return F.one_hot(x.to(torch.int64),4).permute(0,2,1).to(torch.float32).contiguous()

def attribution(model,x,create_graph=False):
    u=x.detach().requires_grad_(True)
    y=model(u)
    gr,=torch.autograd.grad(y.sum(),u,create_graph=create_graph)
    return (gr*u).sum(1)

class Teacher:
    def __init__(self,bank,sign,q=.99,alpha=.05):
        self.bank=bank;self.sign=sign;self.q=q;self.alpha=alpha
        self.masks,self.valid=masks_from_bank(bank)
        if not self.valid.any():raise ValueError('no motifs with >=3 columns on both sides')
        self.cut=None;self.scale=None;self.threshold={}
    @torch.no_grad()
    def fit_sequence(self,bg,batch=32):
        scores=[[] for _ in self.masks]
        for x in bg.split(batch):
            t=profile_targets(encode(x),self.bank)
            for j,z in enumerate(self.masks):scores[j].append(masked_score(t,z).transpose(0,1).reshape(len(self.bank),-1).cpu())
        self.cut=[];self.scale=[]
        for a in scores:
            v=torch.cat(a,1)
            self.cut.append(torch.quantile(v,self.q,dim=1,interpolation='higher').to(self.bank.device))
            self.scale.append(v.std(dim=1,unbiased=False).clamp_min(1e-4).to(self.bank.device))
    @torch.no_grad()
    def fit_sequence_null(self,cal,seed,batch=32):
        # Score-only gate: no network attribution is used. Calibrate maximum
        # standardized score over both folds/windows/orientations using
        # training-pool dinucleotide-preserving shuffled sequences.
        rng=np.random.default_rng(seed);v=[]
        for x in cal.split(batch):
            t=profile_targets(encode(dinuc_shuffle(x,rng)),self.bank)
            q=[self.candidate(t,None,j,True).flatten(1).amax(1).cpu() for j in (1,2)]
            v.append(torch.maximum(*q))
        q=torch.cat(v).numpy();i=min(len(q)-1,math.ceil((len(q)+1)*(1-self.alpha))-1)
        self.threshold['split_seq']=max(-1e-7,float(np.sort(q)[i]))
        return self.threshold['split_seq']
    def loo_scores(self,t):
        # Every candidate's evidence excludes that candidate's target column.
        z=t*self.masks[0][None,:,None,:]
        return z.sum(-1,keepdim=True)-z
    @torch.no_grad()
    def fit_loo(self,bg,cal,seed,batch=32):
        m,W=self.masks[0].shape;self.loo_valid=self.masks[0]&(self.masks[0].sum(1,keepdim=True)>=4)
        total=torch.zeros((m,W),device=self.bank.device,dtype=torch.float64);second=torch.zeros_like(total);n=0
        for ids in bg.split(batch):
            t=profile_targets(encode(ids),self.bank);q=self.loo_scores(t).double()
            total+=q.sum((0,2));second+=q.square().sum((0,2));n+=q.shape[0]*q.shape[2]
        mean=total/n;self.loo_mean=mean.float();self.loo_sd=(second/n-mean.square()).clamp_min(1e-4).sqrt().float()
        rng=np.random.default_rng(seed);v=[]
        for ids in cal.split(batch):
            t=profile_targets(encode(dinuc_shuffle(ids,rng)),self.bank)
            v.append(self.loo_candidate(t).flatten(1).amax(1).cpu())
        q=torch.cat(v).numpy();i=min(len(q)-1,math.ceil((len(q)+1)*(1-self.alpha))-1)
        self.threshold['loo_seq']=float(np.sort(q)[i])
        return self.threshold['loo_seq']
    def loo_candidate(self,t):
        q=(self.loo_scores(t)-self.loo_mean[None,:,None,:])/self.loo_sd[None,:,None,:]
        return q.masked_fill(~self.loo_valid[None,:,None,:],-torch.inf)
    def loo_loss(self,x,a):
        """For EACH target base independently, compare all possible motif
        windows covering it. All candidates' scores exclude THAT base.
        Do not rank selected targets against other target positions.
        Robust shape contrast relative to other columns; not the split
        unit-vector loss, so report as a distinct arm.
        """
        zz=conditioned(a,x,self.mean,self.sd);t=profile_targets(x.detach(),self.bank)
        n,m,S,W=t.shape;L=x.shape[-1]
        with torch.no_grad():
            q=self.loo_candidate(t);best=torch.full((n,L),-torch.inf,device=x.device)
            bm=torch.zeros((n,L),dtype=torch.long,device=x.device);bj=torch.zeros_like(bm)
            # Each offset contributes one candidate per target position.
            for j in range(W):
                v,mi=q[:,:,:,j].max(1);old=best[:,j:j+S];ok=v>old
                best[:,j:j+S]=torch.where(ok,v,old)
                bm[:,j:j+S]=torch.where(ok,mi,bm[:,j:j+S])
                bj[:,j:j+S]=torch.where(ok,torch.full_like(mi,j),bj[:,j:j+S])
            hit=torch.isfinite(best)&(best>self.threshold['loo_seq'])
            ni,pi=torch.nonzero(hit,as_tuple=True);mi=bm[ni,pi];j=bj[ni,pi];si=pi-j
            mask=self.masks[0][mi].clone();mask[torch.arange(len(j),device=x.device),j]=False
            ref=t[ni,mi,si]*self.sign[mi,None]
            def moments(z):
                nn=mask.sum(1).clamp_min(1);mu=(z*mask).sum(1)/nn
                sd=(((z-mu[:,None]).square()*mask).sum(1)/nn).sqrt().clamp_min(.25)
                return mu,sd
            mt,st=moments(ref)
            v=((ref[torch.arange(len(j),device=x.device),j]-mt)/st).clamp(-5,5)
            ma,sa=moments(zz.detach().unfold(1,W,1)[ni,si])
        if not len(ni):return a.sum()*0.,0,0
        u=(zz[ni,pi]-ma)/sa
        return F.smooth_l1_loss(u,v,beta=1.),len(ni),int(hit.any(1).sum())
    def candidate(self,t,z,j,sequence_only=False):
        m=self.masks[j];s=masked_score(t,m)
        ok=s>=self.cut[j][None,:,None]
        valid=(m.sum(1)>=3) if j==0 else self.valid
        ok=ok&valid[None,:,None]
        if sequence_only:
            r=(s-self.cut[j][None,:,None])/self.scale[j][None,:,None]
        else:r=masked_corr(t,z,m)*self.sign[None,:,None]
        return r.masked_fill(~ok,-torch.inf)
    def fit_conditional(self,model,bg,batch=32):
        n=torch.zeros((4,80),device=self.bank.device,dtype=torch.float64)
        a=torch.zeros_like(n);b=torch.zeros_like(n)
        model.eval()
        for ids in bg.split(batch):
            x=encode(ids);v=attribution(model,x).detach().double()
            n+=x.double().sum(0);a+=torch.einsum('nbl,nl->bl',x.double(),v);b+=torch.einsum('nbl,nl->bl',x.double(),v*v)
        if (n<2).any():raise RuntimeError("conditional background contains insufficient base-position support")
        m=a/n;var=(b/n-m*m).clamp_min(0)
        floor=var.mean().sqrt()*.1+1e-7
        self.mean=m.float();self.sd=(var+floor**2).sqrt().float()
    def calibrate(self,model,cal,seed,batch=32):
        # One sequence-level maximum over all eligible motif/window/fold matches.
        # Approximate null, not motif FDR. Separate threshold for full vs split.
        model.eval();gen=torch.Generator(device='cpu').manual_seed(seed)
        v={'full':[],'split':[]}
        for ids in cal.split(batch):
            x=encode(ids);att=attribution(model,x).detach();z=conditioned(att,x,self.mean,self.sd)
            shift=torch.randint(19,62,(len(x),1),generator=gen).to(x.device)
            ix=(torch.arange(80,device=x.device)[None,:]+shift)%80
            z=z.gather(1,ix)
            with torch.no_grad():
                t=profile_targets(x,self.bank)
                q=[self.candidate(t,z,j).flatten(1).amax(1).cpu() for j in range(3)]
                v['full'].append(q[0]);v['split'].append(torch.maximum(q[1],q[2]))
        for name,a in v.items():
            q=torch.cat(a).numpy();i=min(len(q)-1,math.ceil((len(q)+1)*(1-self.alpha))-1)
            # -inf is valid if less than alpha of null sequences have eligibility.
            self.threshold[name]=max(-1.0,float(np.sort(q)[i]))
        return self.threshold.copy()
    def audit(self,model,ids,seed,batch=32):
        # Held-out TRAINING-POOL sequences, never validation/test data.
        model.eval();gen=torch.Generator(device='cpu').manual_seed(seed);rng=np.random.default_rng(seed+1);counts={k:[0,0,0] for k in ('full','split','split_seq','loo_seq')}
        for x0 in ids.split(batch):
            x=encode(x0);z=conditioned(attribution(model,x).detach(),x,self.mean,self.sd)
            shift=torch.randint(19,62,(len(x),1),generator=gen).to(x.device);ix=(torch.arange(80,device=x.device)[None,:]+shift)%80
            znull=z.gather(1,ix)
            with torch.no_grad():
                t=profile_targets(x,self.bank);tn=profile_targets(encode(dinuc_shuffle(x0,rng)),self.bank)
                for mode in counts:
                    if mode=='loo_seq':
                        ra=self.loo_candidate(t).flatten(1).amax(1)>self.threshold[mode]
                        rn=self.loo_candidate(tn).flatten(1).amax(1)>self.threshold[mode]
                        counts[mode][0]+=int(ra.sum());counts[mode][1]+=int(rn.sum());counts[mode][2]+=len(x)
                        continue
                    folds=[0] if mode=='full' else [1,2]
                    seq=(mode=='split_seq');thr=self.threshold[mode]
                    def hit(tt,zz):
                        q=torch.stack([self.candidate(tt,zz,j,seq).flatten(1).amax(1) for j in folds]).amax(0)
                        return torch.isfinite(q)&(q>thr)
                    ra=hit(t,z);rn=hit(tn if seq else t,znull)
                    counts[mode][0]+=int(ra.sum());counts[mode][1]+=int(rn.sum());counts[mode][2]+=len(x)
        return {k:{'actual':v[0]/v[2],'null':v[1]/v[2],'null_type':'dinuc_shuffle' if k in ('split_seq','loo_seq') else 'conditional_shift','n':v[2]} for k,v in counts.items()}
    def loss(self,x,a,mode):
        """Return mean unit-profile error, chosen window count, eligible rows.
        For split evidence A (j=1), the target mask is B (j=2), and vice versa.
        Each fold gets its own winner; do NOT compete across folds (the other
        fold would then indirectly select this fold's target).
        """
        if mode=='loo_seq':return self.loo_loss(x,a)
        zz=conditioned(a,x,self.mean,self.sd)
        folds=[0] if mode=='full' else [1,2]
        seq=mode=='split_seq';thr=self.threshold[mode]
        t=profile_targets(x.detach(),self.bank)
        n,m,S,W=t.shape;losses=[];rows=torch.zeros(n,dtype=torch.bool,device=x.device)
        aw=zz.unfold(1,W,1)
        for j in folds:
            with torch.no_grad():
                q=self.candidate(t,zz.detach(),j,seq).flatten(1)
                vals,idx=q.topk(2 if j==0 else 1,dim=1)
                eligible=torch.isfinite(vals)&(vals>thr)
                ni=torch.arange(n,device=x.device)[:,None].expand_as(idx)[eligible]
                ix=idx[eligible];mi=ix//S;si=ix%S
                rows[ni]=True
                teach_mask=self.masks[0 if j==0 else 3-j][mi]
                v=centered_unit(t[ni,mi,si]*self.sign[mi,None],teach_mask)
            if len(ni):
                u=centered_unit(aw[ni,si],teach_mask)
                losses.append((u-v).square().sum(-1))
        if not losses:return a.sum()*0.,0,int(rows.sum())
        q=torch.cat(losses)
        return q.mean(),len(q),int(rows.sum())

def selftest():
    torch.manual_seed(7);bank=torch.randn(4,4,9);bank[2:]=bank[:2].flip((1,2));sign=torch.tensor([1.,-1.,1.,-1.])
    t=Teacher(bank,sign);assert (t.masks[1]&t.masks[2]).sum()==0
    assert torch.equal(t.masks[0],t.masks[1]|t.masks[2])
    # Change ONLY held-out values in one window, with evidence attribution
    # fixed. Candidate correlation and sequence evidence MUST stay identical.
    # CNN's evidence attribution can indirectly depend on the target base;
    # split_seq avoids that remaining dependence.
    q=torch.randn(1,4,1,9);a=torch.randn(1,9)
    for j in (1,2):
        changed=q+1000*torch.randn_like(q)*t.masks[3-j][None,:,None,:]
        torch.testing.assert_close(masked_score(q,t.masks[j]),masked_score(changed,t.masks[j]))
        torch.testing.assert_close(masked_corr(q,a,t.masks[j]),masked_corr(changed,a,t.masks[j]))
    for j in (1,2):
        v=torch.randn(4,9);u=centered_unit(v,t.masks[j]);assert torch.count_nonzero(u[~t.masks[j]])==0
    # Literal LOO: modify column j in every candidate; j's own score is unchanged.
    q=torch.randn(2,4,3,9)
    for j in range(9):
        changed=q.clone();changed[...,j]+=2*torch.randn_like(changed[...,j])
        torch.testing.assert_close(t.loo_scores(q)[...,j],t.loo_scores(changed)[...,j],atol=2e-6,rtol=1e-6)
    # Forced-positive and forced-zero LOCO loss branches, with gradient checks.
    x=torch.randint(4,(16,80),dtype=torch.uint8);dinuc_shuffle(x,np.random.default_rng(11))
    t.loo_valid=t.masks[0];t.loo_mean=torch.zeros_like(t.masks[0],dtype=torch.float32);t.loo_sd=torch.ones_like(t.loo_mean)
    t.mean=torch.zeros(4,80);t.sd=torch.ones(4,80);t.threshold['loo_seq']=-1e6
    a=torch.randn(4,80,requires_grad=True);loss,n,rows=t.loo_loss(encode(x[:4]),a)
    assert n>0 and rows==4 and loss>0
    loss.backward();assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum()>0
    t.threshold['loo_seq']=1e6;loss,n,rows=t.loo_loss(encode(x[:4]),a)
    assert n==rows==0 and float(loss.detach())==0
    print('PASS forced-hit and no-hit LOCO loss and finite nonzero gradients',flush=True)
    print('PASS held-out target columns cannot affect split evidence; complementary masks and dinucleotide shuffle',flush=True)
if __name__=='__main__':selftest()
