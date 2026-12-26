#!/usr/bin/env python3
"""Real-data test (Agarwal 2025 joint lentiMPRA, 200-bp elements, HepG2/K562/WTC11 specificity scores):
leashed PWMs (revisable) + free filters + shared-rule pair channels built from TFin3D footprint geometry.

Arms: leashed | free | fp_all | fp_all_free | fp_all_shuf | fp_all_free_shuf | fp_nofp | fp_atlas | free_only
Pair channels (shared weight across all pairs of the 48 Tier-1 atlas motifs; site = argmax over positions and strands):
  clash   : footprint body-extent axial overlap in bp (atlas body_pos_min/max, mirrored for reverse-strand sites)
  near    : sites 7-18 bp apart            (atlas-free spacing window; K562 TF-TF dip reported by another thread)
  far     : sites 19-36 bp apart           (atlas-free spacing window)
  helical : -cos(phi_j - phi_i + 2*pi*d/10.5), phi = atlas wedge centre (mirrored for reverse strand), |d| <= 60
Controls: *_shuf permutes (position, strand) among motifs within each sequence (fixed permutation per sequence), breaking
spacing but keeping every site's score and occupancy; shuffled-response nulls (--nulls).
Approximations (documented): positions/strands are treated as constants (argmax subgradient); gradient flows through site score
and occupancy only; geometry is axial/azimuthal only (no radial 3D overlap).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn

LUT = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
PERIOD = 10.5
ARMS = {
    'leashed':          dict(leash=1, free=0, fp=()),
    'free':             dict(leash=1, free=1, fp=()),
    'fp_all':           dict(leash=1, free=0, fp=('clash', 'near', 'far', 'helical')),
    'fp_all_free':      dict(leash=1, free=1, fp=('clash', 'near', 'far', 'helical')),
    'fp_all_shuf':      dict(leash=1, free=0, fp=('clash', 'near', 'far', 'helical'), shuf=1),
    'fp_all_free_shuf': dict(leash=1, free=1, fp=('clash', 'near', 'far', 'helical'), shuf=1),
    'fp_nofp':          dict(leash=1, free=0, fp=('near', 'far')),
    'fp_atlas':         dict(leash=1, free=0, fp=('clash', 'helical')),
    'free_only':        dict(leash=0, free=1, fp=(), m_free=48),
}


def pfm_to_centered_pwm(pfm, width_pad, pseudocount=0.5):          # same convention as footprint_layer.py
    mat = np.asarray(pfm, dtype=np.float64) + pseudocount
    probs = mat / mat.sum(axis=0, keepdims=True)
    lo = np.log2(np.clip(probs / 0.25, 1e-6, None))
    w = lo.shape[1]
    out = np.zeros((4, width_pad), np.float32)
    s = (width_pad - w) // 2
    out[:, s:s + w] = lo.astype(np.float32)
    return out


def load_atlas(path, n=48):
    ent = [e for e in json.load(open(path))['entries'] if e['tier'] == 1][:n]
    wp = max(int(e['width']) for e in ent)
    wp += (wp % 2 == 0)
    pw = np.stack([pfm_to_centered_pwm(e['pfm'], wp) for e in ent])
    ctr = np.array([0.5 * (int(e['width']) + 1) for e in ent])
    env = [e['footprint']['envelope'] for e in ent]
    lo = np.array([v['body_pos_min'] for v in env]) - ctr
    hi = np.array([v['body_pos_max'] for v in env]) - ctr
    phi = np.deg2rad(np.array([v['phi_start'] + 0.5 * v['phi_span'] for v in env]))
    return pw, lo.astype(np.float32), hi.astype(np.float32), phi.astype(np.float32), [e['tf'] for e in ent]


def load_agarwal(pkl):
    m = pd.read_pickle(pkl)
    col = [c for c in m.columns if str(c).startswith('230nt')][0]
    seq = m[col].astype(str).str.slice(15, 215)
    X = np.stack([np.fromiter((LUT.get(c, 0) for c in s), np.int8, 200) for s in seq])
    Y = m[['HepG2, Element Specificity Score', 'K562, Element Specificity Score',
           'WTC11, Element Specificity Score']].to_numpy(np.float32)
    return X, m['Fold'].to_numpy(), Y


def onehot(idx, dev):
    B, L = idx.shape
    x = torch.zeros(B, 4, L, device=dev)
    x.scatter_(1, idx.long().unsqueeze(1), 1.0)
    return x


def scan(x, W):
    """x (B,4,L); W (K,4,w) -> max score, strand, position over both strands (centred, 'same' padding)"""
    p = W.shape[2] // 2
    f = torch.nn.functional.conv1d(x, W, padding=p)
    r = torch.nn.functional.conv1d(x, W.flip(1).flip(2), padding=p)
    z = torch.stack([f, r], 1)                                   # (B,2,K,L)
    B, _, K, L = z.shape
    s, idx = z.permute(0, 2, 1, 3).reshape(B, K, 2 * L).max(-1)
    return s, idx // L, idx % L, z


def pair_channels(o, pos, st, lo0, hi0, phi0, names):
    """vectorised shared-rule pair channels, (B, len(names)); o (B,K) occupancy, pos/st (B,K) float"""
    B, K = o.shape
    sign = 1.0 - 2.0 * st
    lo = torch.where(st == 0, pos + lo0, pos - hi0)
    hi = torch.where(st == 0, pos + hi0, pos - lo0)
    off = (1.0 - torch.eye(K, device=o.device))[None]
    oo = o[:, :, None] * o[:, None, :] * off
    d = pos[:, None, :] - pos[:, :, None]
    ad = d.abs()
    out = []
    for nme in names:
        if nme == 'clash':
            ov = (torch.minimum(hi[:, :, None], hi[:, None, :]) - torch.maximum(lo[:, :, None], lo[:, None, :])).clamp_min(0)
            out.append(0.5 * (oo * ov).sum((1, 2)) / 10.0)
        elif nme == 'near':
            out.append(0.5 * (oo * ((ad >= 7) & (ad <= 18))).sum((1, 2)))
        elif nme == 'far':
            out.append(0.5 * (oo * ((ad >= 19) & (ad <= 36))).sum((1, 2)))
        elif nme == 'helical':
            ph = sign * phi0
            H = -torch.cos(ph[:, None, :] - ph[:, :, None] + 2 * np.pi * d / PERIOD) * (ad <= 60)
            out.append(0.5 * (oo * H).sum((1, 2)))
    return torch.stack(out, 1)


class Net(nn.Module):
    def __init__(self, pw, lo, hi, phi, arm, m_free=24, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.arm = arm
        K = pw.shape[0]
        self.leash = arm['leash']
        self.fpn = list(arm['fp'])
        self.shuf = arm.get('shuf', 0)
        self.gate = 1.0
        self.b = nn.Parameter(torch.zeros(3))
        if self.leash:
            self.register_buffer('F0', torch.tensor(pw))
            self.dF = nn.Parameter(torch.zeros_like(self.F0))
            self.theta = nn.Parameter(0.65 * self.F0.amax(1).sum(1))
            self.a = nn.Parameter(torch.zeros(K, 3))
            for n, v in (('lo0', lo), ('hi0', hi), ('phi0', phi)):
                self.register_buffer(n, torch.tensor(v))
            if self.fpn:
                self.wfp = nn.Parameter(torch.zeros(len(self.fpn), 3))
                self.register_buffer('fp_scale', torch.ones(len(self.fpn)))
        mf = arm.get('m_free', m_free) if arm['free'] else 0
        self.mf = mf
        if mf:
            W = torch.randn(mf, 4, 11, generator=g) * 0.3
            W *= (self.F0.flatten(1).norm(dim=1).mean() if self.leash else 6.0) / W.flatten(1).norm(dim=1)[:, None, None]
            self.W = nn.Parameter(W)
            self.thr_f = nn.Parameter(torch.zeros(mf))
            self.bf = nn.Parameter(torch.zeros(2 * mf, 3))

    def sites(self, x):
        Wl = self.F0 + self.dF
        s, st, pos, _ = scan(x, Wl)
        return s, st.float(), pos.float()

    def channels(self, s, st, pos, perm=None):
        if perm is not None and self.shuf:
            st, pos = st.gather(1, perm), pos.gather(1, perm)
        o = torch.sigmoid((s - self.theta) / 2.0)
        return pair_channels(o, pos, st, self.lo0, self.hi0, self.phi0, self.fpn)

    def forward(self, x, perm=None):
        y = self.b.expand(x.shape[0], 3)
        if self.leash:
            s, st, pos = self.sites(x)
            y = y + (s / 10.0) @ self.a
            if self.fpn:
                ch = self.channels(s, st, pos, perm) / self.fp_scale
                y = y + self.gate * (ch @ self.wfp)
        if self.mf:
            s2, _, _, z = scan(x, self.W)
            C = torch.sigmoid(z - self.thr_f[None, None, :, None]).sum((1, 3))
            y = y + self.gate * (torch.cat([s2 / 10.0, C / 10.0], 1) @ self.bf)
        return y


def fit_one(arm_name, data, seed, n_train, shuffle_y, dev, epochs, bs=256, lr=0.01, lr_f=0.003, leash_l2=0.05,
            warm=3, verbose=False):
    arm = ARMS[arm_name]
    X, folds, Y, pw, lo, hi, phi = data
    rng = np.random.default_rng(seed)
    tr = rng.choice(np.where((folds >= 1) & (folds <= 7))[0], n_train, replace=False)
    va = rng.choice(np.where(folds == 8)[0], 5000, replace=False)
    te = np.where((folds == 9) | (folds == 10))[0]
    mu, sd = Y[tr].mean(0), Y[tr].std(0)
    yt = torch.tensor((Y[tr] - mu) / sd, device=dev)
    if shuffle_y:
        yt = yt[torch.tensor(rng.permutation(len(tr)), device=dev)]
    Xt = torch.tensor(X[tr], device=dev)
    Xv, Xe = torch.tensor(X[va], device=dev), torch.tensor(X[te], device=dev)
    yv = (Y[va] - mu) / sd
    torch.manual_seed(seed)
    net = Net(pw, lo, hi, phi, arm, seed=seed).to(dev)
    K = pw.shape[0]
    pr = np.random.default_rng(10_000 + seed)                    # fixed spacing-shuffle permutation per sequence
    perm_all = {k: torch.tensor(np.argsort(pr.random((len(X_), K)), 1), device=dev) for k, X_ in
                (('tr', Xt), ('va', Xv), ('te', Xe))}
    with torch.no_grad():                                         # fix channel scales on the training data
        if net.leash and net.fpn:
            chs = [net.channels(*net.sites(onehot(Xt[i:i + 512], dev)), None) for i in range(0, len(Xt), 512)]
            net.fp_scale.copy_(torch.cat(chs).std(0).clamp_min(1e-6))
    groups = [dict(params=[p for n, p in net.named_parameters() if n not in ('dF', 'W')], lr=lr),
              dict(params=[p for n, p in net.named_parameters() if n in ('dF', 'W')], lr=lr_f)]
    opt = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def predict(Xs, key):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xs), 1024):
                out.append(net(onehot(Xs[i:i + 1024], dev), perm_all[key][i:i + 1024]).cpu().numpy())
        return np.concatenate(out)

    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        net.gate = 0.0 if (ep < warm and net.leash) else 1.0
        order = torch.tensor(rng.permutation(len(Xt)), device=dev)
        for i in range(0, len(Xt), bs):
            idx = order[i:i + bs]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(onehot(Xt[idx], dev), perm_all['tr'][idx]), yt[idx])
            if net.leash:
                loss = loss + leash_l2 * net.dF.pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        net.gate = 1.0
        v = float(np.mean((predict(Xv, 'va') - yv) ** 2))
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    yh = predict(Xe, 'te') * sd + mu
    ye = Y[te]
    r = [float(np.corrcoef(ye[:, j], yh[:, j])[0, 1]) for j in range(3)]
    r2 = [1 - float(((ye[:, j] - yh[:, j]) ** 2).sum() / ((ye[:, j] - ye[:, j].mean()) ** 2).sum()) for j in range(3)]
    rec = dict(arm=arm_name, n_train=n_train, seed=seed, shuffled_y=int(shuffle_y), val_mse=best,
               r_hepg2=r[0], r_k562=r[1], r_wtc11=r[2], mean_r=float(np.mean(r)), mean_r2=float(np.mean(r2)),
               n_params=sum(p.numel() for p in net.parameters() if p.requires_grad))
    for nme in ('clash', 'near', 'far', 'helical'):
        rec['w_' + nme] = float('nan')
    rec['leash_shift'] = float('nan')
    if net.leash and net.fpn:
        w = net.wfp.detach().cpu().numpy()
        for k, nme in enumerate(net.fpn):
            rec['w_' + nme] = float(w[k].mean())
    if net.leash:
        rec['leash_shift'] = float(net.dF.detach().pow(2).mean().sqrt())
    return rec, yh


def selftest(data, dev):
    """vectorised pair channels vs a plain python loop; gradient flow; determinism"""
    X, folds, Y, pw, lo, hi, phi = data
    net = Net(pw, lo, hi, phi, ARMS['fp_all']).to(dev)
    with torch.no_grad():
        net.theta.copy_(0.5 * net.F0.amax(1).sum(1))
    x = onehot(torch.tensor(X[:6], device=dev), dev)
    s, st, pos = net.sites(x)
    ch = net.channels(s, st, pos).detach().cpu().numpy()
    o = torch.sigmoid((s - net.theta) / 2.0).detach().cpu().numpy()
    st, pos = st.cpu().numpy(), pos.cpu().numpy()
    K = pw.shape[0]
    ref = np.zeros((6, 4))
    for b in range(6):
        for i in range(K):
            for j in range(K):
                if i == j:
                    continue
                sg = lambda t: 1 - 2 * st[b, t]
                lo_ = lambda t: pos[b, t] + lo[t] if st[b, t] == 0 else pos[b, t] - hi[t]
                hi_ = lambda t: pos[b, t] + hi[t] if st[b, t] == 0 else pos[b, t] - lo[t]
                d = pos[b, j] - pos[b, i]
                w = 0.5 * o[b, i] * o[b, j]
                ref[b, 0] += w * max(0.0, min(hi_(i), hi_(j)) - max(lo_(i), lo_(j))) / 10.0
                ref[b, 1] += w * (7 <= abs(d) <= 18)
                ref[b, 2] += w * (19 <= abs(d) <= 36)
                ref[b, 3] += w * (-np.cos(sg(j) * phi[j] - sg(i) * phi[i] + 2 * np.pi * d / PERIOD)) * (abs(d) <= 60)
    err = float(np.abs(ch - ref).max())
    net.gate = 1.0
    net.wfp.data.normal_()
    net.fp_scale.fill_(1.0)
    net(x).sum().backward()
    print(f'selftest: pair-channel max abs diff vs loop = {err:.2e}; grad(theta) finite={bool(torch.isfinite(net.theta.grad).all())}, '
          f'grad(dF) finite={bool(torch.isfinite(net.dF.grad).all())}')
    assert err < 1e-3
    a1, _ = fit_one('fp_all', data, 0, 300, False, dev, epochs=2)
    a2, _ = fit_one('fp_all', data, 0, 300, False, dev, epochs=2)
    print('selftest: determinism, identical mean_r:', a1['mean_r'] == a2['mean_r'], a1['mean_r'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', required=True); ap.add_argument('--atlas', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--arms', nargs='+', default=list(ARMS)); ap.add_argument('--n-train', nargs='+', type=int, default=[4000, 30000])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2]); ap.add_argument('--epochs', type=int, default=0)
    ap.add_argument('--nulls', nargs='*', default=[]); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False   # GPU atomics gave 5e-11 run-to-run differences otherwise
    X, folds, Y = load_agarwal(a.pkl)
    pw, lo, hi, phi, tfs = load_atlas(a.atlas)
    data = (X, folds, Y, pw, lo, hi, phi)
    print(f'data N={len(X)} folds={np.bincount(folds)[1:].tolist()} K={len(tfs)} filters width={pw.shape[2]} device={dev}', flush=True)
    if a.selftest:
        selftest(data, dev)
        return
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, 'agarwal_summary.csv')
    done = set()
    if os.path.exists(fn):
        d = pd.read_csv(fn)
        done = set(zip(d.arm, d.n_train, d.seed, d.shuffled_y))
    t0 = time.time()
    jobs = [(arm, n, s, False) for n in a.n_train for s in a.seeds for arm in a.arms]
    jobs += [(arm, n, s, True) for n in a.n_train for s in a.seeds[:2] for arm in a.nulls]
    for arm, n, s, sh in jobs:
        if (arm, n, s, int(sh)) in done:
            continue
        ep = a.epochs or (40 if n <= 8000 else 20)
        rec, yh = fit_one(arm, data, s, n, sh, dev, ep)
        rec['epochs'] = ep
        pd.DataFrame([rec]).to_csv(fn, mode='a', header=not os.path.exists(fn), index=False)
        if not sh:
            np.save(os.path.join(a.out, f'pred_{arm}_n{n}_s{s}.npy'), yh.astype(np.float32))
        print(f"{arm:17s} n={n:6d} seed={s} sh={int(sh)} mean_r={rec['mean_r']:.4f} R2={rec['mean_r2']:.4f} "
              f"val={rec['val_mse']:.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
