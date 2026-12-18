"""Models for the PFM-vs-CNN comparison.

MotifConvClassifier is the user's class from pfm-based_classifier__8_.ipynb, unchanged except:
  - free_mask is registered in __init__ (the notebook re-registered the buffer after construction)
  - forward returns logits only when return_activations is False, so training loops stay simple
SeqCNN is the plain network from clutter_1.ipynb, unchanged.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class MotifConvClassifier(nn.Module):
    def __init__(self, pfms_padded, n_free=0, use_log_odds=True, free_init_pwms=None,
                 free_mask=None, lock_free_filters=False, use_only_free_for_loss=False,
                 use_floor=False, pool_mix=1.0, use_exponential_activations=False,
                 lock_fixed_alpha=False):
        super().__init__()
        self.use_log_odds = use_log_odds
        self.n_fixed = pfms_padded.shape[0]
        self.n_free = n_free
        self.L_max = pfms_padded.shape[2]
        self.use_only_free_for_loss = use_only_free_for_loss
        self.use_floor = use_floor
        self.pool_mix = float(pool_mix)
        self.use_exponential_activations = use_exponential_activations
        self.exp_cap = 5.0
        self.register_buffer("pfm_fixed", pfms_padded.detach().clone())
        self.raw_alpha_fixed = nn.Parameter(torch.zeros(self.n_fixed), requires_grad=not lock_fixed_alpha)
        self.raw_floor_fixed = nn.Parameter(torch.zeros(self.n_fixed))
        if n_free > 0:
            base = free_init_pwms.detach().clone() if free_init_pwms is not None else torch.rand(n_free, 4, self.L_max)
            self.free_init_pwms = nn.Parameter(base.clone(), requires_grad=False)
            self.free_filters = nn.Parameter(base.clone(), requires_grad=not lock_free_filters)
        else:
            self.free_init_pwms = None; self.free_filters = None
        self.register_buffer("free_mask", free_mask if free_mask is None else free_mask.clone())
        in_features = self.n_free if self.use_only_free_for_loss else self.n_fixed + self.n_free
        self.fc = nn.Linear(in_features, 1)

    def forward(self, x, return_activations=False):
        eps = 1e-6
        alpha = F.softplus(self.raw_alpha_fixed).view(-1, 1, 1)
        pfm_corr = self.pfm_fixed ** alpha
        colsum = pfm_corr.sum(dim=1, keepdim=True)
        colsum = torch.where(colsum == 0, torch.ones_like(colsum), colsum)
        pfm_corr = pfm_corr / colsum
        if self.use_floor:
            fv = (1e-5 + (0.05 - 1e-5) * torch.sigmoid(self.raw_floor_fixed)).view(-1, 1, 1)
            pfm_corr = torch.clamp(pfm_corr, min=fv)
            pfm_corr = pfm_corr / (pfm_corr.sum(dim=1, keepdim=True) + 1e-12)
        if self.use_log_odds:
            fixed_weight = torch.log(pfm_corr + eps) - torch.log(torch.full_like(pfm_corr, 0.25) + eps)
        else:
            fixed_weight = pfm_corr
        free_weight = None
        if self.n_free > 0 and self.free_filters is not None:
            free_weight = self.free_filters * self.free_mask if self.free_mask is not None else self.free_filters
        if self.use_only_free_for_loss:
            all_filters = free_weight
        else:
            all_filters = torch.cat([fixed_weight, free_weight], dim=0) if free_weight is not None else fixed_weight
        x_rc = x.index_select(1, torch.tensor([3, 2, 1, 0], device=x.device)).flip(dims=[2])
        conv_f = F.conv1d(x, all_filters); conv_r = F.conv1d(x_rc, all_filters)
        if self.use_exponential_activations:
            act_f = torch.clamp(torch.exp(torch.clamp(conv_f, max=self.exp_cap)) - 1.0, min=0.0)
            act_r = torch.clamp(torch.exp(torch.clamp(conv_r, max=self.exp_cap)) - 1.0, min=0.0)
        else:
            act_f = F.relu(conv_f); act_r = F.relu(conv_r)
        pooled_max = torch.maximum(act_f.max(dim=2).values, act_r.max(dim=2).values)
        pooled_sum = (act_f.sum(dim=2) + act_r.sum(dim=2)) / (2.0 * act_f.size(2) + 1e-12)
        w = min(max(self.pool_mix, 0.0), 1.0)
        features = w * pooled_max + (1.0 - w) * pooled_sum
        logits = self.fc(features).squeeze(1)
        if not return_activations:
            return logits
        act = torch.maximum(act_f, act_r)
        if self.use_only_free_for_loss:
            return logits, None, act
        return logits, (act[:, :self.n_fixed] if self.n_fixed else None), (act[:, self.n_fixed:] if self.n_free else None)


def activation_overlap_penalty(activ_fixed, activ_free):
    if activ_free is None or activ_free.shape[1] == 0 or activ_fixed is None:
        return torch.tensor(0.0) if activ_free is None else activ_free.new_tensor(0.0)
    return (activ_free.unsqueeze(2) * activ_fixed.unsqueeze(1)).mean()


class SeqCNN(nn.Module):
    def __init__(self, L=80, n_out=1):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 64, 15, padding=7); self.relu1 = nn.ReLU(); self.pool1 = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(64, 64, 7, padding=3); self.relu2 = nn.ReLU(); self.pool2 = nn.MaxPool1d(4)
        self.fc1 = nn.Linear(64 * (L // 16), 64); self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, n_out)

    def forward(self, x, return_activations=False):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.relu3(self.fc1(x.flatten(1)))
        logits = self.fc2(x).squeeze(1)
        return (logits, None, None) if return_activations else logits


def make_free_filters(groups, gapped, L_max, rng):
    """Free-filter init and masks, exactly as the notebook's parameter cell builds them."""
    arrs, masks = [], []
    for g in groups:
        n, width = g["n"], min(g["width"], L_max)
        a = np.zeros((n, 4, L_max), np.float32); m = np.zeros((n, 4, L_max), np.float32)
        for j in range(n):
            for p in range(width): a[j, :, p] = rng.dirichlet([1, 1, 1, 1])
            m[j, :, :width] = 1.0
        arrs.append(a); masks.append(m)
    for g in gapped:
        n, w1, w2, gap = g["n"], g["width1"], g["width2"], g["gap"]
        a = np.zeros((n, 4, L_max), np.float32); m = np.zeros((n, 4, L_max), np.float32)
        s2, e2 = w1 + gap, min(w1 + gap + w2, L_max)
        for j in range(n):
            a[j, :, :] = 0.25
            for p in list(range(w1)) + list(range(s2, e2)): a[j, :, p] = rng.dirichlet([1, 1, 1, 1])
            m[j, :, :w1] = 1.0; m[j, :, s2:e2] = 1.0
        arrs.append(a); masks.append(m)
    if not arrs: return None, None, 0
    A = np.concatenate(arrs, 0); M = np.concatenate(masks, 0)
    return torch.tensor(A), torch.tensor(M), A.shape[0]
