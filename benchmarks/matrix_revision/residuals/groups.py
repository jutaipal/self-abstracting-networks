"""Whole-subtree questions in the small coefficient space."""
import torch


def removed_space(b,groups):
    """groups[j] lists DISTINCT raw column IDs removed in question j.

    Batch questions of equal width. Different depths may have different
    widths, so use one batch per width. No operation scales with n here.
    """
    u=b.t[groups].transpose(-2,-1)
    k=u.shape[-1]
    eye=torch.eye(k,dtype=u.dtype,device=u.device)
    upper=torch.ones_like(eye).triu(1)
    u=u*torch.rsqrt(u.square().sum(-2,keepdim=True))
    for _ in range(k-1):
        u=u@(eye-upper*(u.transpose(-2,-1)@u))
        u=u*torch.rsqrt(u.square().sum(-2,keepdim=True))
    return u


def batch_residuals(b,groups,probes):
    """Return conditional SSE gains and one vector per query, without n by b by p storage."""
    u=removed_space(b,groups)
    c=u.transpose(-2,-1)@b.c
    gain=c.square().sum((-2,-1))
    response=(probes.T@b.q).unsqueeze(1)@u@c
    return gain,probes.T@b.error+response.squeeze(1)


def revise(b,groups,retention):
    """One alternative prediction per row of groups. Preserve b.c for reversal."""
    u=removed_space(b,groups)
    return b.c-(1-retention[:,None,None])*(u@(u.transpose(-2,-1)@b.c))
