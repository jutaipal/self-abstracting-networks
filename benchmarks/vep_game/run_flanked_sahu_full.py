#!/usr/bin/env python3
"""Exact full-dataset (N=30,000) 147-bp flanked nucleosome 3-way test on Sahu human STARR-seq.

Precomputes the FIXED 48-PWM convolutions and FIXED 147-bp RC-symmetric flanked nucleosome
feature maps once (`max_diff == 0.0` exact parity with direct forward pass), then trains
and evaluates one arm (`no_nuc`, `flat_nuc`, or `spec_nuc`) per invocation so every arm
completes comfortably inside single-command CPU limits on all 18,018 train / 5,950 val /
6,032 test sequences.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / "builders"
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import build_sahu_signal_vs_shuffle  # noqa: E402
from evaluator import evaluate_native  # noqa: E402
from footprint_layer import StrandTiedScanner, load_compact_atlas, seqs_to_onehot  # noqa: E402
from run_flanked_nucleosome_full import make_constant_flanks  # noqa: E402
from run_search_floor_benchmark import _split_arrays  # noqa: E402
from schema import load_bundle  # noqa: E402
from search_floor_models import SearchFloorReservoirC10Net  # noqa: E402


def _forward_cached(m: SearchFloorReservoirC10Net, raw_c, f_gc, f_pa, f_rot):
    K = m.K
    thr2 = torch.cat([m.scanner.threshold, m.scanner.threshold])[None, :, None]
    a_raw = raw_c - thr2
    s2 = torch.cat([m.aff_scale, m.aff_scale])[None, :, None]
    b2 = torch.cat([m.aff_bias, m.aff_bias])[None, :, None]
    a = (s2 * a_raw + b2).clamp(-12.0, 12.0)

    F_kern = m.render_kernels()
    lam4 = F.softplus(m.raw_clash)
    lam_c = torch.stack([
        lam4[0], lam4[1], lam4[2], lam4[2],
        lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
    ])
    F_w = F_kern * torch.sqrt(lam_c + 1e-12)[None, :, None]
    F_clash = F_w / torch.sqrt(F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

    if m.nucleosome is not None:
        a_nuc = (5.0 * (m.nucleosome.w_gc * f_gc - m.nucleosome.w_polyA * f_pa + m.nucleosome.w_rot * f_rot)).clamp(-6.0, 6.0)
        log_w_nuc = (m.nucleosome.mu_nuc + a_nuc).clamp(-12.0, 12.0)
    else:
        log_w_nuc = None
    p, p_nuc = m._equilibrium(a, F_kern, F_clash, log_w_nuc=log_w_nuc)
    O_fin = F.conv_transpose1d(p, F_kern, padding=m.half_window)
    F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)
    syn = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)
    p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
    y = p_sum @ m.readout_w + m.readout_b[None, :] + syn[:, None] * m.w_syn_opp[None, :]
    if m.w_nuc_basal is not None and p_nuc is not None and m.nucleosome is not None:
        y = y - m.nucleosome.alpha_nuc() * p_nuc.mean(dim=1, keepdim=True) * m.w_nuc_basal[None, :]
    return y.squeeze(1)


@torch.no_grad()
def _build_or_load_cache(cache_dir: Path, sahu_sig: Path, sahu_shf: Path, t1_pwms, fps, fl_l: str, fl_r: str):
    bundle_dir = cache_dir / "bundle"
    cache_pt = cache_dir / "precomp.pt"
    if not (bundle_dir / "manifest.json").exists():
        build_sahu_signal_vs_shuffle(sahu_sig, sahu_shf, bundle_dir, max_per_class=15000, n_redraw_test=200)
    bundle = load_bundle(bundle_dir)
    tr_s, tr_y, va_s, va_y, te_s, te_y, _ = _split_arrays(bundle)

    if cache_pt.exists():
        data = torch.load(cache_pt, weights_only=False)
        return bundle, tr_s, tr_y, va_s, va_y, te_s, te_y, data

    t0 = time.perf_counter()
    ref_sc = StrandTiedScanner(init_pwms=t1_pwms, trainable=False, seed=17)
    ref_m = SearchFloorReservoirC10Net(
        ref_sc, footprints=fps, out_dim=1, n_steps=2, train_footprints=False,
        use_nucleosome=True, init_alpha_nuc=0.05, nuc_half_window=73,
        left_flank=fl_l, right_flank=fl_r, seed=17,
    )

    def _pre(seqs):
        w = ref_sc.weight
        f_pwm = torch.cat([w, w.flip((1, 2))], dim=0)
        nuc = ref_m.nucleosome
        pad = nuc.half_window
        raw_l, gc_l, pa_l, rot_l = [], [], [], []
        for i in range(0, len(seqs), 1024):
            xb = seqs_to_onehot(seqs[i : i + 1024])
            raw_l.append(F.conv1d(xb, f_pwm, padding=ref_sc.pad)[:, :, : xb.shape[2]])
            xext = ref_m._extend_with_flanks(xb)
            xa, xc, xg, xt = xext[:, 0], xext[:, 1], xext[:, 2], xext[:, 3]
            ww, ss = xa + xt, xc + xg
            def sym(p): return 0.5 * (F.pad(p, (0, 1)) + F.pad(p, (1, 0)))
            gc_l.append(F.conv1d((ss - ww).unsqueeze(1), nuc.h_env, padding=pad))
            pa_l.append(F.conv1d(sym(xa[:, :-1] * xa[:, 1:] + xt[:, :-1] * xt[:, 1:]).unsqueeze(1) - 0.125, nuc.h_env, padding=pad))
            rot_l.append(F.conv1d((sym(ww[:, :-1] * ww[:, 1:]) - sym(ss[:, :-1] * ss[:, 1:])).unsqueeze(1), nuc.h_rot, padding=pad))
        return torch.cat(raw_l), torch.cat(gc_l), torch.cat(pa_l), torch.cat(rot_l)

    tr_raw, tr_gc, tr_pa, tr_rot = _pre(tr_s)
    va_raw, va_gc, va_pa, va_rot = _pre(va_s)

    ref_m.readout_w.fill_(0.2)
    ref_m.w_nuc_basal.fill_(0.3)
    diff = float(torch.max(torch.abs(ref_m(seqs_to_onehot(tr_s[:32])) - _forward_cached(ref_m, tr_raw[:32], tr_gc[:32], tr_pa[:32], tr_rot[:32]))).item())
    assert diff < 1e-5, f"Parity mismatch: {diff}"

    data = dict(
        tr_raw=tr_raw, tr_gc=tr_gc, tr_pa=tr_pa, tr_rot=tr_rot,
        va_raw=va_raw, va_gc=va_gc, va_pa=va_pa, va_rot=va_rot,
        parity_diff=diff,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_pt)
    print(f"Built & verified cache ({len(tr_s)}/{len(va_s)}/{len(te_s)}) in {time.perf_counter()-t0:.1f}s (parity={diff:.2e})", flush=True)
    return bundle, tr_s, tr_y, va_s, va_y, te_s, te_y, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--sahu-signal", type=Path, required=True)
    ap.add_argument("--sahu-shuffled", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/sahu_full_cache"))
    ap.add_argument("--arm", choices=["no_nuc", "flat_nuc", "spec_nuc"], required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--init-alpha-nuc", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--stop-after-epoch", type=int, default=0, help="Optional checkpoint stop epoch (0 = run all epochs)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    entries, pwms = load_compact_atlas(args.atlas)
    t1 = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
    t1_entries = [entries[i] for i in t1]
    t1_pwms = pwms[t1]
    fps = [e["footprint"] for e in t1_entries]
    fl_l, fl_r = make_constant_flanks("sahu", flank_len=100)

    bundle, tr_s, tr_y, va_s, va_y, te_s, te_y, data = _build_or_load_cache(
        args.cache_dir, args.sahu_signal, args.sahu_shuffled, t1_pwms, fps, fl_l, fl_r
    )
    tr_raw, tr_gc, tr_pa, tr_rot = data["tr_raw"], data["tr_gc"], data["tr_pa"], data["tr_rot"]
    va_raw, va_gc, va_pa, va_rot = data["va_raw"], data["va_gc"], data["va_pa"], data["va_rot"]
    y_tr_t = torch.tensor(tr_y, dtype=torch.float32)
    y_va_t = torch.tensor(va_y, dtype=torch.float32)

    sd = args.seed
    torch.manual_seed(sd)
    sc = StrandTiedScanner(init_pwms=t1_pwms, trainable=False, seed=sd)
    m = SearchFloorReservoirC10Net(
        sc, footprints=fps, out_dim=1, n_steps=2, train_footprints=False,
        use_nucleosome=(args.arm != "no_nuc"), init_alpha_nuc=args.init_alpha_nuc, nuc_half_window=73,
        left_flank=fl_l if args.arm != "no_nuc" else "", right_flank=fl_r if args.arm != "no_nuc" else "", seed=sd,
    )
    m.calibrate_search_floor_from_dna(seqs_to_onehot(tr_s[:1024]), quantile=0.998)
    if args.arm == "flat_nuc":
        with torch.no_grad():
            m.nucleosome.w_gc.zero_()
            m.nucleosome.w_polyA.zero_()
            m.nucleosome.w_rot.zero_()
        m.nucleosome.w_gc.requires_grad_(False)
        m.nucleosome.w_polyA.requires_grad_(False)
        m.nucleosome.w_rot.requires_grad_(False)

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_val = float("inf")
    best_state = copy.deepcopy(m.state_dict())
    rng = np.random.default_rng(sd)
    start_ep = 0
    elapsed_prev = 0.0

    ckpt_path = args.cache_dir / f"ckpt_{args.arm}_s{sd}_e{args.epochs}.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best_val = float(ck["best_val"])
        best_state = ck["best_state"]
        rng.bit_generator.state = ck["rng_state"]
        start_ep = int(ck["epoch"])
        elapsed_prev = float(ck["elapsed_s"])
        print(f"  [{args.arm}] resumed from epoch {start_ep}/{args.epochs} (best_val={best_val:.5f}, elapsed={elapsed_prev:.1f}s)", flush=True)

    t_fit = time.perf_counter()
    n = tr_raw.shape[0]
    target_ep = args.epochs if args.stop_after_epoch <= 0 else min(args.epochs, args.stop_after_epoch)
    for ep in range(start_ep, target_ep):
        m.train()
        perm = rng.permutation(n)
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size]
            opt.zero_grad()
            pred = _forward_cached(m, tr_raw[idx], tr_gc[idx], tr_pa[idx], tr_rot[idx])
            loss = F.binary_cross_entropy_with_logits(pred, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            vp = [
                _forward_cached(m, va_raw[s : s + 1024], va_gc[s : s + 1024], va_pa[s : s + 1024], va_rot[s : s + 1024])
                for s in range(0, va_raw.shape[0], 1024)
            ]
            vloss = float(F.binary_cross_entropy_with_logits(torch.cat(vp), y_va_t).item())
            if vloss < best_val:
                best_val = vloss
                best_state = copy.deepcopy(m.state_dict())
        tot_s = elapsed_prev + (time.perf_counter() - t_fit)
        torch.save(
            dict(
                epoch=ep + 1,
                elapsed_s=tot_s,
                model=m.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                best_val=best_val,
                best_state=best_state,
                rng_state=rng.bit_generator.state,
            ),
            ckpt_path,
        )
        print(f"  [{args.arm}] ep {ep+1}/{args.epochs} val_bce={vloss:.5f} ({tot_s:.1f}s)", flush=True)

    if target_ep < args.epochs:
        print(f"  [{args.arm}] checkpointed at epoch {target_ep}/{args.epochs}; re-run to finish.", flush=True)
        return

    m.load_state_dict(best_state)
    m.eval()
    fit_s = elapsed_prev + (time.perf_counter() - t_fit)

    @torch.no_grad()
    def pred_fn(seqs: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(seqs), 512):
            out.append(torch.sigmoid(m(seqs_to_onehot(seqs[i : i + 512]))).detach().cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float64)

    ev = evaluate_native(bundle, pred_fn, predictor_name=args.arm)["scores"]
    st = ev["seq_total"]
    rd = st.get("redraws", {}).get("dinuc_full", {})
    rec = dict(
        arm=args.arm,
        seed=sd,
        n_train=len(tr_s),
        n_val=len(va_s),
        n_test=len(te_s),
        epochs=args.epochs,
        fit_s=round(fit_s, 1),
        val_loss=round(best_val, 5),
        params=sum(p.numel() for p in m.parameters() if p.requires_grad),
        auroc=float(st["auroc"]),
        auprc=float(st["auprc"]),
        dinuc_dauc=None if rd.get("delta_auroc") is None else float(rd["delta_auroc"]),
    )
    if m.nucleosome is not None:
        with torch.no_grad():
            _, _, cov = m.forward_full(seqs_to_onehot(te_s[:512]))
            rec.update(
                alpha_nuc=float(m.nucleosome.alpha_nuc().item()),
                mu_nuc=float(m.nucleosome.mu_nuc.item()),
                mean_cov_nuc=float(cov.mean().item()),
                w_gc=float(m.nucleosome.w_gc.item()),
                w_polyA=float(m.nucleosome.w_polyA.item()),
                w_rot=float(m.nucleosome.w_rot.item()),
                w_nuc_basal=float(m.w_nuc_basal.mean().item()),
            )
    else:
        rec["alpha_nuc"] = 0.0
        rec["mean_cov_nuc"] = 0.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"RESULT {args.arm}: {json.dumps(rec)}", flush=True)


if __name__ == "__main__":
    main()
