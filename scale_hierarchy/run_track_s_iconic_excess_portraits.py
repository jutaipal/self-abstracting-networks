r"""Track S — Single Iconic Portrait minus All Other Humans ("Excess Mona Lisa" & "Excess Girl with a Pearl Earring"):
Computes the pure 0th+1st+2nd-order opponent-color (`Y, R-G, B-Y`) Mallat Wavelet Scattering
excess of a SINGLE iconic historical painting strictly against the **240-Human Modern Photograph
Population Null (LFW)**, and inverts both:
  - Print 15: Excess Mona Lisa (`Human_Mean + alpha * (Mona_Lisa - Humanity)`, 2400x2400 @ 300 DPI)
  - Print 16: Excess Girl with a Pearl Earring (`Human_Mean + alpha * (Vermeer - Humanity)`, 2400x2400 @ 300 DPI)
  - Plus Pure Differential Auras (`Painting - Humanity` alone, zero mean-human base!) showing
    literally what Leonardo's sfumato and Vermeer's ultramarine chiaroscuro add/subtract relative
    to 240 real human faces!
Zero photo initialization in synthesis, zero brushstroke filters, zero neural networks!
"""
import json
import os
import time
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from smooth_autoseed import _excess_density_and_grad
from run_track_k_multimode_mws_and_prints import rgb_to_opponent
from run_track_m_pure_mode_inversion import mws_oriented_s1_diff
from run_track_p_platonic_cat_and_human_color import clean_deblock_rgb, save_framed_300dpi_print
from run_track_q_individual_excess_portraits import invert_individual_excess_portrait, _crop_resize_rgb

HUMAN_DIR = "/home/agy/.gemini/antigravity-cli/scratch/human_images_data"
OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_s_results"
PRINTS_DIR = os.path.join(OUT_DIR, "prints_300dpi")
os.makedirs(PRINTS_DIR, exist_ok=True)


def load_painting_face_crop(path, box_xyxy, size=128):
    im = Image.open(path).convert("RGB")
    crop = im.crop(box_xyxy).resize((size, size), Image.Resampling.LANCZOS)
    return clean_deblock_rgb(np.asarray(crop, dtype=np.float32) / 255.0, sigma=0.65)


@torch.no_grad()
def compute_single_image_vs_humanity_field(single_ch, other_ch_imgs, mws_128, bandwidth=0.30, n_null_reps=29, alpha=0.05, device="cuda", seed=42):
    """Compare a SINGLE iconic portrait's spatial scattering vectors (196 interior cells) against
    the 240-Human Population Null! Discovers which wavelet-scattering modes in the single painting
    are statistically enriched strictly over real human photographs, and returns the exact
    0th + 1st + 2nd-order excess field (`Painting - Humanity`)."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    M_one = encode_images_to_maps([single_ch], mws_128, device=dev)   # (1, 28, 16, 16)
    M_oth = encode_images_to_maps(other_ch_imgs, mws_128, device=dev) # (240, 28, 16, 16)
    n_o = M_oth.shape[0]

    ch_mu = M_oth.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = M_oth.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)

    def to_sphere(Mt):
        Ms = (Mt - ch_mu) / ch_sd
        return F.normalize(Ms[:, :, 1:-1, 1:-1].permute(0, 2, 3, 1).reshape(-1, Mt.shape[1]), dim=1)

    Z_obs = to_sphere(M_one)  # (196, 28)
    Z_oth = to_sphere(M_oth)
    Z_null_ref = Z_oth[torch.randperm(Z_oth.shape[0], device=dev)[:min(12000, Z_oth.shape[0])]]

    # Empirical null supremum: compare single RANDOM real humans (n=1!) against the rest of humanity!
    null_sups = []
    for r in range(n_null_reps):
        pick = int(rng.integers(0, n_o))
        Z1 = to_sphere(M_oth[pick:pick + 1])
        dr, _, _, _ = _excess_density_and_grad(Z1, Z1, Z_null_ref, inv_h2)
        null_sups.append(float(dr.max().item()))
    null_sup_arr = np.array(null_sups, dtype=np.float64)

    # Non-subtractive shoulder discovery of modes enriched in this painting over single real humans!
    d0, _, _, _ = _excess_density_and_grad(Z_obs, Z_obs, Z_null_ref, inv_h2)
    kept_vecs, modes = [], []
    for _ in range(8):
        if kept_vecs:
            KV = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev)
            elig = torch.where((Z_obs @ KV.T).max(dim=1).values < 0.78)[0]
            if elig.numel() < 5:
                break
            Z_cur = Z_obs[elig].clone()
        else:
            Z_cur = Z_obs.clone()
        KV_t = torch.from_numpy(np.stack(kept_vecs, axis=0)).to(dev) if kept_vecs else None
        for step in range(10):
            dv, _, _, grad = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
            g_tan = grad - (grad * Z_cur).sum(dim=1, keepdim=True) * Z_cur
            gn = torch.linalg.norm(g_tan, dim=1, keepdim=True).clamp(min=1e-6)
            Z_next = F.normalize(Z_cur + (0.04 * (0.90 ** step)) * (g_tan / gn), dim=1)
            dn, _, _, _ = _excess_density_and_grad(Z_next, Z_obs, Z_null_ref, inv_h2)
            Z_cur = torch.where((dn > dv)[:, None], Z_next, Z_cur)
        df, pof, pnf, _ = _excess_density_and_grad(Z_cur, Z_obs, Z_null_ref, inv_h2)
        if KV_t is not None:
            df = torch.where((Z_cur @ KV_t.T).max(dim=1).values < 0.78, df, torch.full_like(df, -1e9))
        bi = int(torch.argmax(df).item())
        sc = float(df[bi].item())
        p_emp = float(1 + np.sum(null_sup_arr >= sc)) / (n_null_reps + 1)
        if p_emp > alpha or sc <= 0.0:
            break
        v = Z_cur[bi].cpu().numpy().astype(np.float32)
        if kept_vecs and any(float(np.dot(v, kv)) >= 0.78 for kv in kept_vecs):
            break
        kept_vecs.append(v)
        modes.append(dict(vec=v, enrichment=round(float(pof[bi].item() / max(1e-7, pnf[bi].item())), 2), p_emp=round(p_emp, 4)))

    # Project difference onto rich excess subspace: discovered modes + top-6 principal excess axes of (M_one - M_oth)
    # so fine spatial sfumato / turban / pearl details are preserved while staying strictly inside scattering space!
    Ms_one = (M_one[0] - ch_mu[0]) / ch_sd[0]
    Ms_oth = (M_oth - ch_mu) / ch_sd
    Ms_oth_mean = 0.5 * (Ms_oth.mean(dim=0) + torch.flip(Ms_oth.mean(dim=0), dims=[2]))
    diff_Ms = Ms_one - Ms_oth.mean(dim=0)

    # Combine discovered modes with top-6 SVD directions of diff_Ms for full high-fidelity scattering inversion
    U_svd, _, _ = torch.linalg.svd(diff_Ms.reshape(28, -1), full_matrices=False)
    basis_cols = [U_svd[:, :6]]
    if modes:
        V_m = torch.from_numpy(np.stack([m["vec"] for m in modes], axis=0)).to(dev).T
        basis_cols.insert(0, V_m)
    Q, _ = torch.linalg.qr(torch.cat(basis_cols, dim=1))
    P_excess = Q @ Q.T
    Ms_excess_proj = torch.einsum("cd,dhw->chw", P_excess, diff_Ms)

    stride = 2 ** mws_128.J
    X1 = torch.from_numpy(single_ch[None, None, :, :]).float().to(dev)
    Xo = torch.from_numpy(np.stack(other_ch_imgs)[:, None, :, :]).float().to(dev)
    s0_1 = torch.fft.ifft2(torch.fft.fft2(X1) * mws_128.phi_hat).real[0, 0, ::stride, ::stride]
    s0_o = torch.fft.ifft2(torch.fft.fft2(Xo) * mws_128.phi_hat).real[:, 0, ::stride, ::stride].mean(dim=0)
    s0_o_sym = 0.5 * (s0_o + torch.flip(s0_o, dims=[1]))
    s0_diff = s0_1 - s0_o

    from vision_asa import soft_local_normalize
    def pop_s1(imgs):
        ns = [soft_local_normalize(im, sigma_bg=10.0, eps_floor=0.04) for im in imgs]
        xb = torch.from_numpy(np.stack(ns)[:, None, :, :]).float().to(dev)
        return mws_oriented_s1_diff(mws_128, xb).mean(dim=0)

    s1_1 = pop_s1([single_ch])
    s1_o = pop_s1(other_ch_imgs)

    return dict(
        n_modes=len(modes),
        max_enrichment=max([m["enrichment"] for m in modes], default=0.0),
        ch_mu=ch_mu, ch_sd=ch_sd, P_excess=P_excess,
        Ms_oth_mean=Ms_oth_mean, Ms_excess_proj=Ms_excess_proj,
        s0_oth_mean=s0_o_sym, s0_diff=s0_diff,
        s1_oth_mean=s1_o, s1_diff=(s1_1 - s1_o),
    )


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK S: SINGLE ICONIC PORTRAIT MINUS ALL OTHER HUMANS ================", flush=True)

    # Load 240 real LFW humans as the Humanity Population Null
    lfw = fetch_lfw_people(data_home=HUMAN_DIR, color=True, resize=1.0, min_faces_per_person=10)
    imgs_raw = lfw.images
    if imgs_raw.max() > 1.5:
        imgs_raw = imgs_raw / 255.0
    rng = np.random.default_rng(2026)
    idx = rng.permutation(len(imgs_raw))[:240]
    other_humans = [_crop_resize_rgb(imgs_raw[i], size=128) for i in idx]
    oY, oRG, oBY = [list(x) for x in zip(*[rgb_to_opponent(im) for im in other_humans])]

    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    mws_256 = RotationInvariantMWS2D(H=256, W=256, J=3, L=6, device=device)

    paintings = [
        dict(
            key="mona_lisa", title="Excess Mona Lisa", num=15,
            path=os.path.join(HUMAN_DIR, "mona_lisa.jpg"),
            box=(295, 190, 615, 510),  # Eye-aligned 320x320 crop matching LFW geometry!
            mat=(0.956, 0.944, 0.918), # Warm Renaissance parchment mat
            alpha_s0=1.25, alpha_s12=1.85,
        ),
        dict(
            key="pearl_earring", title="Excess Girl with a Pearl Earring", num=16,
            path=os.path.join(HUMAN_DIR, "pearl_earring.jpg"),
            box=(200, 155, 740, 695),  # Face + iconic blue/yellow turban + pearl earring!
            mat=(0.085, 0.095, 0.115), # Deep Dutch museum charcoal mat
            alpha_s0=1.20, alpha_s12=1.85,
        ),
    ]

    results = {}
    viz = {}
    for pi, p in enumerate(paintings):
        print(f"\n  --- Processing '{p['title']}' vs. 240 Real Humans ---", flush=True)
        crop = load_painting_face_crop(p["path"], p["box"], size=128)
        sY, sRG, sBY = rgb_to_opponent(crop)

        fY  = compute_single_image_vs_humanity_field(sY,  oY,  mws_128, device=device, seed=10 + pi)
        fRG = compute_single_image_vs_humanity_field(sRG, oRG, mws_128, device=device, seed=20 + pi)
        fBY = compute_single_image_vs_humanity_field(sBY, oBY, mws_128, device=device, seed=30 + pi)
        print(f"    Single-Painting-over-Humanity Excess Modes: Y={fY['n_modes']} ({fY['max_enrichment']:.1f}x) | "
              f"RG={fRG['n_modes']} ({fRG['max_enrichment']:.1f}x) | BY={fBY['n_modes']} ({fBY['max_enrichment']:.1f}x)", flush=True)

        # Invert BOTH full Excess Portrait (256x256 -> 300 DPI) AND Pure Differential Aura (Painting - Humanity alone!)
        p256 = invert_individual_excess_portrait(
            mws_256, fY, fRG, fBY, H=256, W=256, steps=360, lr=0.070,
            alpha_s0=p["alpha_s0"], alpha_s12=p["alpha_s12"], pure_diff_only=False, seed=9100 + pi, device=device,
        )
        aura = invert_individual_excess_portrait(
            mws_128, fY, fRG, fBY, H=128, W=128, steps=280, lr=0.072,
            pure_diff_only=True, seed=9200 + pi, device=device,
        )

        out_p = os.path.join(PRINTS_DIR, f"mws_autoseed_print_{p['num']:02d}_excess_{p['key']}.png")
        frame_v = 0.85 if p["mat"][0] < 0.2 else 0.14
        up = save_framed_300dpi_print(p256, out_p, mat_rgb=p["mat"], frame_val=frame_v)
        print(f"    Saved Print {p['num']} (300 DPI): {out_p}", flush=True)

        results[p["key"]] = dict(
            title=p["title"],
            modes=dict(Y=fY["n_modes"], RG=fRG["n_modes"], BY=fBY["n_modes"]),
            max_enrichment=dict(Y=fY["max_enrichment"], RG=fRG["max_enrichment"], BY=fBY["max_enrichment"]),
            print_path=out_p,
        )
        viz[p["key"]] = dict(crop=crop, portrait_up=up, aura=aura, title=p["title"], num=p["num"], res=results[p["key"]])

    with open(os.path.join(OUT_DIR, "track_s_iconic_excess_portraits.json"), "w") as f:
        json.dump(dict(elapsed_sec=round(time.time() - t0, 1), paintings=results), f, indent=2)

    make_track_s_figure(viz)


def make_track_s_figure(viz):
    fig = plt.figure(figsize=(15.4, 9.8), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track S: Single Iconic Portrait minus All Other Humans — Excess Mona Lisa & Excess Vermeer",
        fontsize=12.1, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.946,
        "Pure 0th+1st+2nd-Order Opponent-Color Morlet Wavelet Scattering Inversion from Random Noise · Statistical Null = 240 Modern Human Portraits (LFW)",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    gs = fig.add_gridspec(2, 3, left=0.04, right=0.97, top=0.885, bottom=0.055, wspace=0.18, hspace=0.28)
    for row_i, key in enumerate(["mona_lisa", "pearl_earring"]):
        v = viz[key]
        r = v["res"]

        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.imshow(v["crop"])
        ax0.set_title(f"Source Framing (128×128)\n{v['title'].replace('Excess ', '')}", fontsize=8.6, fontweight="bold", pad=5)
        ax0.set_xticks([]); ax0.set_yticks([])

        ax1 = fig.add_subplot(gs[row_i, 1])
        au = v["aura"][8:-8, 8:-8, :]
        lo, hi = np.percentile(au, [1.5, 98.5])
        ax1.imshow(np.clip((au - lo) / max(hi - lo, 1e-5), 0.0, 1.0))
        ax1.set_title(f"Pure Differential Aura:\n{v['title'].replace('Excess ', '')} − 240 Humans\n(Excess Modes: Y={r['modes']['Y']}, RG={r['modes']['RG']}, BY={r['modes']['BY']})",
                      fontsize=8.2, fontweight="bold", pad=5)
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2 = fig.add_subplot(gs[row_i, 2])
        ax2.imshow(v["portrait_up"][::4, ::4])
        ax2.set_title(f"Print {v['num']}: {v['title']}\n(Pure Scattering Inversion, 300 DPI)", fontsize=8.6, fontweight="bold", pad=5)
        ax2.set_xticks([]); ax2.set_yticks([])

    pdf_p = os.path.join(OUT_DIR, "track_s_iconic_excess_portraits.pdf")
    png_p = os.path.join(OUT_DIR, "track_s_iconic_excess_portraits.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    main()
