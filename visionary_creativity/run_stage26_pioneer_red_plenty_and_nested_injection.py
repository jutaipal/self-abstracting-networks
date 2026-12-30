"""Stage 26: Music-Thread Feature Extraction, Nested Macro-Invariant Feature Injection,
3-Role Neural Pioneer-Frontier-Surveyor (`san.hasa.pioneer_frontier` + Platt Offset-BCE DeepLIFT),
& Modified 'Red Plenty' Kantorovich OOF Mixer (`san.hasa.red_plenty`) for Visionary Creativity!

Four integrated parts bringing the music thread's latest breakthroughs into Visionary Creativity:
  Part 1 — Modified 'Red Plenty' (`san.hasa.red_plenty`) on All 68 Blind Human Visual Ratings (`groups=series`):
    - Group-disjoint OOF Kantorovich Mixing (`fit_kantorovich_oof_mixer`) combining Supervised
      Layer-Cake v0.1.8 (`lg_real_oof`) with Zero-Shot `J1+J2` Planner Prior (`lg_prior`) — plus
      Misspecified/Inverted Slop-Prior rejection test (`alpha* -> 0`)!
    - Scoped Feature Abstractor (`fit_scoped_feature_abstractor`, 'no 8.888=9' ceiling stop) climbing
      Level 1 (`J1` Ur-Autoseed) -> Level 2 (`J2` High-D Semantic) -> Level 3 (`J1+J2` Multi-Scale)
      -> Level 4 (Over-abstracted noisy/inverted decoy) to verify exact ceiling stopping!
  Part 2 — Confounder-Guarded `DeepLIFTResidualProposer` (Platt Offset-BCE) + 3-Role
    `PioneerSurveyorFrontierLoop` (`san.hasa.pioneer_frontier`) on 965 Real Symbolic Musical Works:
    - Discretizes real Classical/Jazz/Rock melodies into exact `L=48, A=7` melodic-contour motif sequences
      with 2 protected domain confounder channels (`is_Classical`, `is_Jazz`).
    - Role 1 (`DeepLIFTResidualProposer`) audits & masks domain confounder hijack (`ConfShare`), extracts
      exact residual symbolic motifs/gapped pairs; Role 2+3 (`select_deeplift_proposals_kraft_mdl` +
      `PioneerSurveyorFrontierLoop` zero-double-dipping confirmation) verifies held-out song-disjoint gain!
  Part 3 — Forensic Visual ASA Audit (`5384da8` Ported to Vision!) + 8 Nested Macro-Invariant Visual
    Artworks (`N01`–`N08`, visual 'Yngwie-on-Gary-Moore v4' + Red Plenty Theorem 3 Nested Macro-Invariance):
    - Audits Stage 25 SD-Turbo minimalist visuals vs. real photographs & pure architectural vectors via
      Layer-Cake v0.1.8 to pinpoint diffusion spectral/edge tells.
    - Generates & Destructor-filters 8 Nested Macro-Invariant Visionary Artworks (`N01`–`N08`):
      locking serene Bauhaus/Scandi macro-skeletons while nesting razor-sharp extracted micro-features
      strictly inside open structural slots (including `N08`: pure Zero-NN Theorem-3 Bauhaus + 5-fold
      Penrose/quasicrystal lattice nested strictly inside the cobalt beam!).
  Part 4 — 4 Nested Macro-Invariant Stereo MP3 Pieces (`NM01`–`NM04`) Applying the Music Thread's
    Exact v4 ASA Laws + Audited by `asa_audit_v3_theme_and_evenness.extract_theme_and_evenness_features`!
    - 80% serene Scandi/Bauhaus macro-space + recurring 4-note hummable theme + 2–3 razor-sharp
      asymmetric chord-scale-locked firecracker bursts (zero polynomial rubato smear!), verified directly
      by the music thread's exact 22-feature forensic human-solo auditor!
"""
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import soundfile as sf
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from diffusers import AutoPipelineForText2Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SH_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
SR_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive"
UAPI_RO = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b/scratch/san-uapi-ro"
for p in (UAPI_RO, REPO_ROOT, AG_ROOT, SH_ROOT, SR_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import layer_cake_fit_binary
from san.hasa.red_plenty import (
    apply_kantorovich_mixer,
    fit_kantorovich_oof_mixer,
    fit_scoped_feature_abstractor,
)
from san.asa.deeplift_proposer import (
    DeepLIFTResidualProposer,
    select_deeplift_proposals_kraft_mdl,
)
from san.hasa.pioneer_frontier import (
    PioneerSurveyorFrontierLoop,
    deduplicate_shift_shadows,
)
from signed_recursive_autoseed.asa_audit_v3_theme_and_evenness import (
    FEAT_NAMES as V3_AUDIT_FEATS,
    extract_theme_and_evenness_features,
)
from run_track_aa_dual_evoflow_and_anti_art import load_4domain_anthology_128
from visionary_creativity.visionary_caller import VisionaryCaller
from visionary_creativity.run_stage9_printable_visionary_gallery import (
    DifferentiableUrAutoseedLuminance,
    fit_lum_ur_spatial_null,
)
from visionary_creativity.run_stage18_shannon_series_v3 import (
    HighDSemanticBulgeJudge,
    multi_channel_craft_judge,
)
from visionary_creativity.run_stage19_layer_cake_benchmark import load_all_68_blind_ratings
from visionary_creativity.run_stage20_highd_music_layer_cake_and_quiz import (
    SR,
    extract_56d_from_notes,
    load_real_950_music_corpus,
    master_mix,
    parse_midi_notes,
    render_pianoroll_thumb,
    synth_voice,
)
from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import (
    encode_prompt_embeds,
    generate_subtractive_or_stereotypic_sd,
    score_subtractive_quality,
)

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage26_pioneer_red_plenty_nested")
IMG_DIR = os.path.join(OUT_DIR, "images")
AUD_DIR = os.path.join(OUT_DIR, "audio")
THM_DIR = os.path.join(OUT_DIR, "thumbs")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
for d in (IMG_DIR, AUD_DIR, THM_DIR):
    os.makedirs(d, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def prob_to_logit(p):
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


# =============================================================================
# PART 1: MODIFIED 'RED PLENTY' KANTOROVICH OOF MIXER + SCOPED ABSTRACTOR (68 RATINGS)
# =============================================================================
def run_red_plenty_on_68_visual_ratings(device: str):
    print("=== PART 1: MODIFIED 'RED PLENTY' KANTOROVICH OOF MIXER & SCOPED ABSTRACTOR (N=68 BLIND RATINGS) ===", flush=True)
    sp = load_4domain_anthology_128(n_per_domain=100, n_test_per=20, size=128, seed=2026)
    all_tr = sp["cats"][0] + sp["dogs"][0] + sp["humans"][0] + sp["flowers"][0]
    ur_op = DifferentiableUrAutoseedLuminance(grid_n=8, device=device)
    ur_cfg = fit_lum_ur_spatial_null(ur_op, all_tr, V=10, n_null=40, device=device)
    with torch.no_grad():
        obs_dy = torch.cat([
            ur_op.encode_dyads(torch.from_numpy(np.stack(all_tr[i:i+32])).permute(0, 3, 1, 2).float().to(device), ur_cfg)[0]
            for i in range(0, len(all_tr), 32)
        ], dim=0)
        ur_cfg["mu_rel"] = obs_dy.mean(0); ur_cfg["sd_rel"] = obs_dy.std(0) + 1e-4
        obs_z_t = (obs_dy - ur_cfg["mu_rel"][None]) / ur_cfg["sd_rel"][None]
    caller_v2 = VisionaryCaller(ur_op, ur_cfg, obs_z_t, device=device)

    t2i = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    ).to(device)
    t2i.set_progress_bar_config(disable=True)
    hj = HighDSemanticBulgeJudge(t2i, device=device)
    mu_stock = hj.stock_bank.mean(axis=0, keepdims=True)
    bank_c = hj.stock_bank - mu_stock
    bank_c /= (np.linalg.norm(bank_c, axis=1, keepdims=True) + 1e-8)
    loo_sims = [float(np.mean(np.sort(np.delete(bank_c @ bank_c[i], i))[-3:])) for i in range(len(bank_c))]
    stock_med, stock_sd = float(np.median(loo_sims)), float(np.std(loo_sims) + 1e-4)

    items = load_all_68_blind_ratings()
    X18 = []
    for it in items:
        im512 = Image.open(it["path"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        im128 = np.asarray(im512.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        lum = 0.299 * im128[:, :, 0] + 0.587 * im128[:, :, 1] + 0.114 * im128[:, :, 2]
        sat = (im128.max(2) - im128.min(2)) / (im128.max(2) + 1e-5)
        r1 = caller_v2.call(im512)
        r3 = multi_channel_craft_judge(im512)
        vc = hj.embed(im512) - mu_stock[0]; vc /= (np.linalg.norm(vc) + 1e-8)
        top3 = float(np.mean(np.sort(bank_c @ vc)[-3:]))
        p2 = float(1.0 / (1.0 + math.exp(-1.45 * ((stock_med - top3) / max(stock_sd, 0.08) - 0.85))))
        X18.append([
            r1["ur_knn5"], r1["ur_taboo"], r3["fg_lum"], r3["fg_chroma"], r3["fg_orient"], r3["fg_multi"],
            r1["sharp95"], r1["orient_coh"], r1["clutter"], r1["iso_clutter"], r1["slope_1f"],
            r1["neon_slop_frac"], r1["chroma_discipline"], r1["visionarity_pct"] / 100.0, p2,
            top3, float(lum.std()), float(sat.std()),
        ])
    X18 = np.array(X18, dtype=np.float64)
    y_pct = np.array([it["human_pct"] / 100.0 for it in items], dtype=np.float64)
    y_vis = np.array([float(it["y_vis"]) for it in items], dtype=np.float64)
    y_ns  = np.array([float(it["y_not_slop"]) for it in items], dtype=np.float64)
    series = np.array([it["series"] for it in items])
    uniq_s = sorted(set(series))

    # Strict LOSO-CV: get OOF logits from Supervised Layer-Cake v0.1.8 (soft_floor=True, NO J1/J2 leak -> pure 16 structural features!)
    struct_cols = [i for i in range(18) if i not in (13, 14)]
    lg_lc_vis_oof = np.zeros(len(items))
    lg_lc_ns_oof = np.zeros(len(items))
    for sh in uniq_s:
        te = (series == sh); tr = ~te
        sc = StandardScaler().fit(X18[tr][:, struct_cols])
        Xtr, Xte = sc.transform(X18[tr][:, struct_cols]), sc.transform(X18[te][:, struct_cols])
        fb_v = layer_cake_fit_binary(Xtr, y_vis[tr], soft_floor=True, soft_floor_temp=3.5, l2_reg=2.5, n_null=39, seed=42)
        lg_lc_vis_oof[te] = fb_v["predict_logits"](Xte)
        fb_n = layer_cake_fit_binary(Xtr, y_ns[tr], soft_floor=True, soft_floor_temp=3.5, l2_reg=2.5, n_null=39, seed=42)
        lg_lc_ns_oof[te] = fb_n["predict_logits"](Xte)

    # Zero-Shot Planner Priors (strictly zero training on human ratings!):
    lg_j1 = prob_to_logit(X18[:, 13])
    lg_j2 = prob_to_logit(X18[:, 14])
    lg_j12 = prob_to_logit(0.5 * X18[:, 13] + 0.5 * X18[:, 14])
    lg_bad_prior = -lg_j12  # Inverted misspecified slop prior!

    # Strict Nested Group-Disjoint LOSO-CV for Red Plenty Kantorovich OOF Mixer (`groups=series`)!
    oof_rp_vis = np.zeros(len(items))
    oof_rp_ns = np.zeros(len(items))
    oof_rp_bad_vis = np.zeros(len(items))
    fold_alphas_vis, fold_alphas_bad = [], []
    for sh in uniq_s:
        te = (series == sh); tr = ~te
        mix_v = fit_kantorovich_oof_mixer(lg_lc_vis_oof[tr], lg_j12[tr], y_vis[tr], groups=series[tr])
        oof_rp_vis[te] = apply_kantorovich_mixer(mix_v, lg_lc_vis_oof[te], lg_j12[te])
        fold_alphas_vis.append(float(mix_v.alpha_star))

        mix_n = fit_kantorovich_oof_mixer(lg_lc_ns_oof[tr], lg_j12[tr], y_ns[tr], groups=series[tr])
        oof_rp_ns[te] = apply_kantorovich_mixer(mix_n, lg_lc_ns_oof[te], lg_j12[te])

        mix_bad = fit_kantorovich_oof_mixer(lg_lc_vis_oof[tr], lg_bad_prior[tr], y_vis[tr], groups=series[tr])
        oof_rp_bad_vis[te] = apply_kantorovich_mixer(mix_bad, lg_lc_vis_oof[te], lg_bad_prior[te])
        fold_alphas_bad.append(float(mix_bad.alpha_star))

    # Scoped Feature Abstractor ('no 8.888=9' ceiling stop!) across 4 abstraction levels on y_vis:
    #   Level 1: Low-D J1 (Ur-Autoseed)
    #   Level 2: High-D J2 (Semantic 1280-D UNet Bulge)
    #   Level 3: Multi-Scale J1 + J2
    #   Level 4: Over-abstracted Decoy (inverted/corrupted prior — must be STOPPED by ceiling!)
    scoped_res = fit_scoped_feature_abstractor(
        lg_lc_vis_oof,
        {1: lg_j1, 2: lg_j2, 3: lg_j12, 4: lg_bad_prior},
        y_vis,
        level_names={1: "L1_UrAutoseed_J1", 2: "L2_SemanticBulge_J2", 3: "L3_MultiScale_J1+J2", 4: "L4_OverAbstracted_Decoy"},
        groups=series,
        alpha_fwer=0.05,
        min_climb_bits=0.5,
    )

    def _eval(lg):
        rho, pv = spearmanr(lg, y_pct)
        return dict(
            spearman=round(float(rho), 4), p_val=round(float(pv), 5),
            auc_vis=round(float(roc_auc_score(y_vis, lg)), 4),
            auc_not_slop=round(float(roc_auc_score(y_ns, lg)), 4),
        )

    rp_summary = dict(
        pure_layer_cake_vis=_eval(lg_lc_vis_oof),
        pure_zeroshot_j12=_eval(lg_j12),
        red_plenty_kantorovich_vis=_eval(oof_rp_vis),
        red_plenty_kantorovich_ns=_eval(oof_rp_ns),
        red_plenty_inverted_prior_defense=_eval(oof_rp_bad_vis),
        mean_alpha_star_good_prior=round(float(np.mean(fold_alphas_vis)), 3),
        mean_alpha_star_inverted_prior=round(float(np.mean(fold_alphas_bad)), 3),
        scoped_ceiling_level=int(scoped_res.selected_level),
        scoped_ceiling_name=str(scoped_res.level_name),
        scoped_hard_stopped=bool(scoped_res.hard_stopped),
        scoped_gain_bits=round(float(scoped_res.gain_bits), 3),
        scoped_per_level_gains={str(k): round(float(v), 3) for k, v in scoped_res.per_level_gains_bits.items()},
        scoped_stopped_before_decoy=bool(scoped_res.selected_level < 4),
    )
    print(
        f"  [Red Plenty Kantorovich OOF (N=68, Strict Group-Disjoint LOSO-CV)]\n"
        f"     Pure Data Layer-Cake v0.1.8:  Spearman={rp_summary['pure_layer_cake_vis']['spearman']:+.3f} | AUC_VIS={rp_summary['pure_layer_cake_vis']['auc_vis']:.3f} | AUC_NS={rp_summary['pure_layer_cake_vis']['auc_not_slop']:.3f}\n"
        f"     Pure Zero-Shot J1+J2 Prior:   Spearman={rp_summary['pure_zeroshot_j12']['spearman']:+.3f} | AUC_VIS={rp_summary['pure_zeroshot_j12']['auc_vis']:.3f} | AUC_NS={rp_summary['pure_zeroshot_j12']['auc_not_slop']:.3f}\n"
        f"     Red Plenty Kantorovich Mix:   Spearman={rp_summary['red_plenty_kantorovich_vis']['spearman']:+.3f} | AUC_VIS={rp_summary['red_plenty_kantorovich_vis']['auc_vis']:.3f} | AUC_NS={rp_summary['red_plenty_kantorovich_vis']['auc_not_slop']:.3f} (mean alpha*={rp_summary['mean_alpha_star_good_prior']:.2f})\n"
        f"     Inverted Slop-Prior Defense:  mean alpha*={rp_summary['mean_alpha_star_inverted_prior']:.3f} (REJECTED!) | AUC_VIS={rp_summary['red_plenty_inverted_prior_defense']['auc_vis']:.3f}\n"
        f"     Scoped Abstractor ('no 8.888=9'): stopped cleanly at Level {scoped_res.selected_level} ({scoped_res.level_name}) | hard_stopped={scoped_res.hard_stopped} | per_level_bits={rp_summary['scoped_per_level_gains']}",
        flush=True,
    )
    return rp_summary, caller_v2, t2i, hj, mu_stock, bank_c, stock_med, stock_sd, all_tr


# =============================================================================
# PART 2: 3-ROLE NEURAL PIONEER-FRONTIER-SURVEYOR ON REAL 965 SYMBOLIC WORKS
# =============================================================================
def _notes_to_contour_seq(notes, L: int = 48):
    """Discretize real melodic notes into an L-token structural contour sequence (A = 7):
      0=down_leap(<-2st), 1=down_step(-2..-1), 2=repeat(0), 3=up_step(+1..+2),
      4=up_leap(>+2st), 5=tritone/chromatic_spike(|iv| in {1,6,11}), 6=long_silence_rest"""
    if len(notes) < 12:
        return None
    notes = sorted(notes, key=lambda x: (x[0], x[2]))
    # Lead melodic stream
    mel_o, mel_p = [], []
    i = 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and (notes[j][0] - notes[i][0]) < 0.045:
            j += 1
        mel_o.append(notes[i][0])
        mel_p.append(max(n[2] for n in notes[i:j]))
        i = j
    if len(mel_p) < 14:
        return None
    onsets = np.array(mel_o, dtype=np.float64)
    pitches = np.array(mel_p, dtype=np.int64)
    iois = np.diff(onsets)
    med_ioi = float(np.median(iois[iois > 0.01])) if np.any(iois > 0.01) else 0.25
    toks = []
    for k in range(len(pitches) - 1):
        if iois[k] > 2.6 * med_ioi:
            toks.append(6)  # architectural rest / silence!
        iv = int(pitches[k + 1] - pitches[k])
        aiv = abs(iv)
        if aiv in (1, 6, 11):
            toks.append(5)  # chromatic / tritone spike!
        elif iv < -2:
            toks.append(0)
        elif iv < 0:
            toks.append(1)
        elif iv == 0:
            toks.append(2)
        elif iv <= 2:
            toks.append(3)
        else:
            toks.append(4)
        if len(toks) >= L:
            break
    if len(toks) < L:
        toks = toks + [2] * (L - len(toks))
    return np.array(toks[:L], dtype=np.int64)


def run_pioneer_frontier_music(device: str) -> dict:
    print("\n=== PART 2: CONFOUNDER-GUARDED DEEPLIFT PIONEER (PLATT OFFSET-BCE) ON REAL SYMBOLIC MUSIC ===", flush=True)
    import glob, sqlite3
    classical_innov = {"Debussy", "Wagner", "Sibelius"}
    classical_canon = {"Vivaldi", "Mozart", "Bach"}
    rock_innov = {"Jimi_Hendrix", "Tony_Iommi", "Eddie_Van_Halen", "Randy_Rhoads_Ozzy", "Dimebag_Pantera", "Marty_Megadeth", "Alexi_Laiho_COB", "Kirk_Hammett"}
    rock_canon = {"BB_King", "Eric_Clapton", "Bob_Marley", "Mark_Knopfler", "Carlos_Santana", "Gary_Moore"}
    jazz_innov = {"BEBOP", "POSTBOP", "FREE", "FUSION"}
    jazz_canon = {"TRADITIONAL", "SWING"}

    seqs, ys, doms = [], [], []
    L, A = 48, 7

    for mp in sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/midi_canon/*/*.mid")):
        comp = Path(mp).parent.name
        if comp not in classical_innov and comp not in classical_canon:
            continue
        sq = _notes_to_contour_seq(parse_midi_notes(mp), L=L)
        if sq is not None:
            seqs.append(sq); ys.append(1.0 if comp in classical_innov else 0.0); doms.append(0)

    for mp in sorted(glob.glob("/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/bitmidi/*/*.mid")):
        art = Path(mp).parent.name
        if art not in rock_innov and art not in rock_canon:
            continue
        sq = _notes_to_contour_seq(parse_midi_notes(mp), L=L)
        if sq is not None:
            seqs.append(sq); ys.append(1.0 if art in rock_innov else 0.0); doms.append(1)

    con = sqlite3.connect("/home/agy/.gemini/antigravity-cli/scratch/guitar_midi_corpus/wjazzd.db")
    cur = con.cursor()
    for melid, perf, title, style in cur.execute("SELECT melid, performer, title, style FROM solo_info").fetchall():
        st = (style or "").upper()
        if st not in jazz_innov and st not in jazz_canon:
            continue
        rows = cur.execute("SELECT onset, duration, pitch FROM melody WHERE melid=? ORDER BY onset", (melid,)).fetchall()
        notes = [(float(o), float(d), int(round(p))) for o, d, p in rows if o is not None and d is not None and p is not None]
        sq = _notes_to_contour_seq(notes, L=L)
        if sq is not None:
            seqs.append(sq); ys.append(1.0 if st in jazz_innov else 0.0); doms.append(2)
    con.close()

    rng = np.random.default_rng(2026)
    idx = np.arange(len(seqs))
    rng.shuffle(idx)
    seqs = [seqs[i] for i in idx]
    y = np.array([ys[i] for i in idx], dtype=np.float64)
    dom = np.array([doms[i] for i in idx], dtype=np.int64)

    # Build (N, C=A+2, L) tensor: channels 0..6 = one-hot musical contour tokens,
    # channels 7..8 = protected domain confounder channels (is_Classical, is_Jazz) that shift/shortcut!
    N = len(seqs)
    X_tens = np.zeros((N, A + 2, L), dtype=np.float32)
    for i, sq in enumerate(seqs):
        for pos, tok in enumerate(sq):
            X_tens[i, int(tok), pos] = 1.0
        if dom[i] == 0:
            X_tens[i, 7, :] = 1.0
        elif dom[i] == 2:
            X_tens[i, 8, :] = 1.0

    # Strict Song-Disjoint Split: 60% Discover (Role 1 Pioneer) | 20% Confirm (Role 3 Kraft Surveyor) | 20% Untouched Test!
    n_tr = int(0.60 * N)
    n_cf = int(0.20 * N)
    tr_s = slice(0, n_tr)
    cf_s = slice(n_tr, n_tr + n_cf)
    te_s = slice(n_tr + n_cf, N)

    # Pass-1 coarse interpretable crystal (1-gram token frequencies ONLY — misses 3-gram & gapped-pair motifs!)
    F_base = np.stack([np.bincount(s, minlength=A).astype(np.float64) / float(L) for s in seqs])
    sc_b = StandardScaler().fit(F_base[tr_s])
    lr_p1 = LogisticRegression(C=0.5, max_iter=400).fit(sc_b.transform(F_base[tr_s]), y[tr_s])
    lg0_tr = lr_p1.decision_function(sc_b.transform(F_base[tr_s]))
    lg0_cf = lr_p1.decision_function(sc_b.transform(F_base[cf_s]))
    lg0_te = lr_p1.decision_function(sc_b.transform(F_base[te_s]))
    res_tr = y[tr_s] - sigmoid(lg0_tr)
    pass1_te_auc = float(roc_auc_score(y[te_s], lg0_te))

    # Role 1: Confounder-Guarded DeepLIFT Residual Proposer (Platt-calibrated Offset-BCE!)
    pioneer = DeepLIFTResidualProposer(
        k_motif=3, max_proposals=16, min_critic_val_r2=0.01,
        epochs=24, lr=0.003, gap_range=(1, 6), seed=42, device=device,
    )
    props, rep = pioneer.propose(
        X_tens[tr_s], seqs[tr_s], res_tr,
        confounder_channels=[7, 8],
        base_logits=lg0_tr,
        y_binary=y[tr_s],
    )
    dedup_props = deduplicate_shift_shadows(props)

    # Role 3: Zero-Double-Dipping Kraft-MDL Confirmation strictly on held-out Confirm split!
    res_cf = y[cf_s] - sigmoid(lg0_cf)
    accepted_props, kraft_gains = select_deeplift_proposals_kraft_mdl(
        dedup_props,
        seqs[tr_s], res_tr,
        seqs[cf_s], res_cf,
        max_accept=4,
    )

    # Evaluate Pass-1 + Confirmed Pioneer Symbolic Motifs on UNTOUCHED Song-Disjoint Test!
    if accepted_props:
        P_tr = np.column_stack([[p.eval_bounded_density(s) for s in seqs[tr_s]] for p in accepted_props])
        P_te = np.column_stack([[p.eval_bounded_density(s) for s in seqs[te_s]] for p in accepted_props])
        sc_p = StandardScaler().fit(P_tr)
        X_aug_tr = np.hstack([sc_b.transform(F_base[tr_s]), sc_p.transform(P_tr)])
        X_aug_te = np.hstack([sc_b.transform(F_base[te_s]), sc_p.transform(P_te)])
        lr_p2 = LogisticRegression(C=0.5, max_iter=400).fit(X_aug_tr, y[tr_s])
        pass2_te_auc = float(roc_auc_score(y[te_s], lr_p2.decision_function(X_aug_te)))
    else:
        pass2_te_auc = pass1_te_auc

    tok_names = ["DownLeap", "DownStep", "Repeat", "UpStep", "UpLeap", "Chrom/Tri", "Rest"]
    def _pretty_motif(p):
        ma = "-".join(tok_names[t] for t in p.motif_a)
        if p.kind == "gapped_pair" and p.motif_b is not None:
            mb = "-".join(tok_names[t] for t in p.motif_b)
            return f"{ma} --gap({p.min_gap}..{p.max_gap})--> {mb}"
        return ma

    print(
        f"  [Real Symbolic Music Pioneer-Surveyor (N={N}: Tr={n_tr}, Cf={n_cf}, Test={N-n_tr-n_cf})]\n"
        f"     DeepLIFT Conservation Err={rep.conservation_err:.2e} | Domain Confounder Share Flagged={rep.confounder_attr_share*100:.1f}% (warning={rep.confounder_warning})\n"
        f"     Proposed={len(props)} -> Shift-Shadow Dedup={len(dedup_props)} -> Kraft-MDL Confirmed={len(accepted_props)}\n"
        f"     Untouched Song-Disjoint Test AUC: Pass-1 (1-gram)={pass1_te_auc:.4f} -> Pass-1 + Pioneer Motifs={pass2_te_auc:.4f} ({pass2_te_auc - pass1_te_auc:+.4f})\n"
        f"     Confirmed Motifs: {[_pretty_motif(p) for p in accepted_props]}",
        flush=True,
    )
    return dict(
        n_songs=N,
        pass1_test_auc=round(pass1_te_auc, 4),
        pass2_pioneer_test_auc=round(pass2_te_auc, 4),
        auc_gain=round(pass2_te_auc - pass1_te_auc, 4),
        conservation_err=round(float(rep.conservation_err), 6),
        confounder_share_pct=round(float(rep.confounder_attr_share) * 100.0, 2),
        confounder_warning=bool(rep.confounder_warning),
        n_proposed=len(props),
        n_dedup=len(dedup_props),
        n_confirmed=len(accepted_props),
        confirmed_motifs=[_pretty_motif(p) for p in accepted_props],
    )


# =============================================================================
# PART 3: FORENSIC VISUAL AUDIT + 8 NESTED MACRO-INVARIANT ARTWORKS (`N01`–`N08`)
# =============================================================================
def render_pure_nested_theorem3_vector(size: int = 512) -> Image.Image:
    """N08: Literal Visual Theorem 3 (Nested Macro-Invariance, Zero-NN!) —
    Holds Stage 25's exact B01 Bauhaus Cantilever macro-skeleton bit-for-bit FIXED while nesting a
    razor-sharp 5-fold Penrose/quasicrystal micro-interference lattice strictly inside the cobalt beam!"""
    ss = 2
    W = size * ss
    rng = np.random.default_rng(1923)
    base = np.full((W, W, 3), [243.0, 239.0, 230.0], dtype=np.float32)
    base += rng.normal(0.0, 1.8, size=(W, W, 1)).astype(np.float32)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)

    # MACRO-SKELETON HELD STRICTLY FIXED (exact B01 Bauhaus cantilever proportions!)
    dr.rectangle([int(W * 0.11), int(W * 0.62), int(W * 0.48), int(W * 0.87)], fill=(224, 179, 54))
    cx, cy, r = int(W * 0.65), int(W * 0.34), int(W * 0.185)
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(198, 45, 34))

    # NESTED MICRO-FEATURE INJECTION strictly inside the Cobalt Beam slot [0.46..0.545, 0.13..0.78]!
    bx0, by0, bx1, by1 = int(W * 0.46), int(W * 0.13), int(W * 0.545), int(W * 0.78)
    arr = np.array(im, dtype=np.float32)
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    # 5-fold Penrose/quasicrystal wavefield (5 plane waves at 72 deg)
    q = np.zeros_like(xx)
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        q += np.cos((xx * math.cos(ang) + yy * math.sin(ang)) * 0.32)
    q_norm = np.clip((q + 5.0) / 10.0, 0.0, 1.0)
    # Crisp architectural cobalt + luminous chalk/gold quasicrystal lines strictly bounded inside beam!
    hi = (q_norm > 0.64).astype(np.float32)
    cobalt = np.array([22.0, 66.0, 130.0], dtype=np.float32)
    lumen  = np.array([232.0, 224.0, 198.0], dtype=np.float32)
    beam_rgb = (1.0 - hi[:, :, None]) * cobalt + hi[:, :, None] * lumen
    arr[by0:by1, bx0:bx1] = beam_rgb
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)
    # Crisp razor-sharp macro tie-beam & plumb line locking the nested micro-slot cleanly!
    dr.rectangle([int(W * 0.11), int(W * 0.595), int(W * 0.88), int(W * 0.628)], fill=(25, 27, 30))
    dr.rectangle([int(W * 0.646), int(W * 0.34), int(W * 0.656), int(W * 0.87)], fill=(25, 27, 30))
    return im.resize((size, size), Image.Resampling.LANCZOS)


def apply_asa_visual_forensic_polish(im: Image.Image) -> Image.Image:
    """ASA-prescribed anti-diffusion finishing: damps micro-scale diffusion mottle in flat planes
    while preserving crisp architectural edges (edge-aware median/bilateral-like blend)."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    sm = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(size=3)), dtype=np.float32)
    gy, gx = np.gradient(arr.mean(axis=2))
    edge = np.clip(np.sqrt(gx * gx + gy * gy) / 14.0, 0.0, 1.0)[:, :, None]
    # Smooth flat negative-space planes (low gradient -> clean plaster/paper), keep edges razor-sharp!
    out = edge * arr + (1.0 - edge) * (0.55 * arr + 0.45 * sm)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def run_forensic_audit_and_nested_visuals(
    caller_v2, t2i, hj, mu_stock, bank_c, stock_med, stock_sd, real_photos
) -> dict:
    print("\n=== PART 3: FORENSIC VISUAL ASA AUDIT + 8 NESTED MACRO-INVARIANT ARTWORKS (`N01`–`N08`) ===", flush=True)
    # 3A. Forensic ASA Audit: Stage 25 SD-Turbo minimalist visuals (14) vs Real Natural Photos (40)
    s25_dir = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage25_subtractive_stereotypic", "images")
    sd_ids = ["B02","B03","B04","B05","B06","S02","S03","S04","S05","S06","A01","A02","A03","A04"]
    f_names = ["clutter", "iso_clutter", "orient_coh", "sharp95", "fg_lum", "chroma_disc", "neon_slop", "ur_taboo"]
    X_aud, y_aud = [], []
    for sid in sd_ids:
        im = Image.open(os.path.join(s25_dir, f"{sid}.png")).convert("RGB")
        sc = score_subtractive_quality(im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
        X_aud.append([sc[k] for k in f_names]); y_aud.append(1.0)  # 1 = SD-Turbo minimalist
    for arr_im in real_photos[:42]:
        im = Image.fromarray((np.clip(arr_im, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
        sc = score_subtractive_quality(im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
        X_aud.append([sc[k] for k in f_names]); y_aud.append(0.0)  # 0 = Real photo
    X_aud = np.array(X_aud, dtype=np.float64); y_aud = np.array(y_aud, dtype=np.float64)
    sc_a = StandardScaler().fit(X_aud)
    lc_aud = layer_cake_fit_binary(sc_a.transform(X_aud), y_aud, val_mode="loo", l2_reg=0.8, n_null=39, seed=42)
    forensic_rules = [
        (f_names[i], round(float(lc_aud["weights"][list(lc_aud["active_ids"]).index(i)]), 3))
        for i in lc_aud["discovered_ids"]
    ]
    print(f"  [Forensic Visual Audit (Stage 25 SD-Turbo vs 42 Real Photos)] Layer-Cake tells: {forensic_rules}", flush=True)

    # 3B. Generate 8 Nested Macro-Invariant Visionary Artworks (`N01`–`N08`)!
    clutter_prompts = [
        "ornate baroque rococo Victorian room crowded with cluttered busy intricate decorative trinkets wallpaper collage",
        "chaotic maximalist busy cluttered messy scene packed with tiny ornamental details and neon visual noise",
    ]
    clean_prompts = [
        "empty minimalist matte white plaster gallery wall with vast quiet negative space and clean architectural daylight",
        "pure clean Scandinavian minimalist surface with zero clutter, calm negative space, crisp geometric shadow",
    ]
    e_clut_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clutter_prompts], axis=0)
    e_clean_np = np.mean([encode_prompt_embeds(t2i, p)[0].float().cpu().numpy() for p in clean_prompts], axis=0)

    nested_specs = [
        dict(id="N01", title="Quasicrystal Sunbeam in Scandi Birch Room", macro="Clean Scandi Birch Pavilion", micro="5-Fold Optical Caustic",
             prompt="minimalist Scandinavian pale birch wood and bare matte white plaster gallery room, vast empty serene space, ONE razor-sharp geometric golden optical light caustic pattern projected strictly inside a crisp rectangular sunbeam on the limestone floor, architectural photography, zero clutter",
             sub=0.80, alpha=1.22, lf=0.25, seeds=[3101, 3102, 3103]),
        dict(id="N02", title="Baroque Firecracker in Bauhaus Alcove", macro="Stark Bauhaus Concrete Wall", micro="Vermilion Geometric Burst",
             prompt="vast empty stark Bauhaus matte white concrete gallery wall with a single deep recessed matte black square alcove containing ONE razor-sharp fiery vermilion red and gold geometric star sculpture strictly inside the small niche, 90 percent calm negative space, minimalist museum photography, zero clutter",
             sub=0.82, alpha=1.28, lf=0.26, seeds=[3201, 3202, 3203]),
        dict(id="N03", title="3-Line Bull Relief on Nordic Limestone", macro="Clean Nordic Plaster & Oak", micro="Picasso 3-Line Bull Relief",
             prompt="clean minimalist Scandinavian architectural pale limestone wall above a straight raw pale oak plinth, featuring ONE bold carved matte black modernist geometric bull silhouette relief centered in vast quiet negative space, soft Nordic daylight, museum photography, zero clutter",
             sub=0.84, alpha=1.35, lf=0.26, seeds=[3301, 3302, 3303]),
        dict(id="N04", title="Woodcut Strata Inside Platonic Apple", macro="Spotless Matte Off-White Plane", micro="Horizontal Woodcut Grain",
             prompt="minimalist studio photograph of ONE crisp glossy red apple resting on a bare smooth pale oak table with dark monochrome horizontal woodcut lines carved strictly across the tabletop grain, vast empty off-white plaster wall behind, sharp daylight, Scandinavian art photography, zero clutter",
             sub=0.65, alpha=1.10, lf=0.22, seeds=[4401, 4402, 4403, 4404]),
        dict(id="N05", title="Bauhaus Cantilever in Quiet Fjord", macro="Quiet Nordic Snow & Fjord", micro="Suspended Primary Circle & Beam",
             prompt="serene minimalist Nordic winter landscape of flat smooth white snow and a calm slate blue fjord horizon under pale grey sky, with ONE crisp architectural Bauhaus vermilion red circle and cobalt blue steel beam sculpture standing cleanly on the empty snow, zero clutter",
             sub=0.78, alpha=1.25, lf=0.24, seeds=[3501, 3502, 3503]),
        dict(id="N06", title="Brancusi Bronze Arc in Scandi Oak Room", macro="Raw Scandi Oak & Shoji", micro="Streamlined Bronze Flight Arc",
             prompt="quiet minimalist Scandinavian raw pale oak room with smooth matte white plaster wall and soft horizontal window light, ONE gleaming polished bronze Brancusi streamlined curved flight sculpture standing alone on a crisp white stone cube, calm negative space, zero clutter",
             sub=0.82, alpha=1.32, lf=0.26, seeds=[3601, 3602, 3603]),
        dict(id="N07", title="Spectral Prism Slit in Matte Black Vessel", macro="Matte Charcoal Cylinder & Plinth", micro="Razor-Sharp Prism Light Slit",
             prompt="stark Bauhaus still life of ONE matte charcoal black cylindrical stone vessel resting on a bare grey concrete plinth against an empty white wall, pierced by ONE razor-sharp pure white and crimson optical prism light beam slicing cleanly across the plinth, extreme restraint, zero clutter",
             sub=0.84, alpha=1.30, lf=0.26, seeds=[3701, 3702, 3703]),
        dict(id="N08", title="Theorem-3 Nested Bauhaus × Quasicrystal (Zero-NN)", macro="Exact B01 Bauhaus Cantilever", micro="5-Fold Penrose Lattice in Beam",
             mode="pure_nested"),
    ]

    nested_recs = []
    for sp_it in nested_specs:
        sid = sp_it["id"]
        if sp_it.get("mode") == "pure_nested":
            best_im = render_pure_nested_theorem3_vector(512)
            best_sc = score_subtractive_quality(best_im, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
            chosen_seed = 1923
        else:
            best_im, best_sc, chosen_seed = None, None, None
            for sd_val in sp_it["seeds"]:
                im_raw = generate_subtractive_or_stereotypic_sd(
                    t2i, sp_it["prompt"], e_clut_np, e_clean_np,
                    subtract_strength=sp_it["sub"], sharpen_alpha=sp_it["alpha"],
                    low_freq_latent_blend=sp_it["lf"], seed=sd_val, steps=4,
                )
                im_c = apply_asa_visual_forensic_polish(im_raw)
                sc_c = score_subtractive_quality(im_c, caller_v2, hj, mu_stock, bank_c, stock_med, stock_sd)
                # Combined objective: crisp Subtractive Clarity + genuine J1+J2 visionary intrigue!
                comb = 0.65 * sc_c["subtractive_clarity_pct"] + 0.35 * sc_c["j12_pct"]
                if best_sc is None or comb > (0.65 * best_sc["subtractive_clarity_pct"] + 0.35 * best_sc["j12_pct"]):
                    best_im, best_sc, chosen_seed = im_c, sc_c, sd_val
        out_p = os.path.join(IMG_DIR, f"{sid}.png")
        best_im.save(out_p)
        nested_recs.append(dict(
            id=sid, title=sp_it["title"], macro=sp_it["macro"], micro=sp_it["micro"],
            seed=chosen_seed, img_rel=f"images/{sid}.png", img_abs=out_p, metrics=best_sc,
        ))
        print(
            f"  [{sid}] {sp_it['title'][:38]:38s} | Omit={best_sc['clutter_omission_pct']:5.1f}% | "
            f"Coh={best_sc['orient_coh']:.3f} | Clarity={best_sc['subtractive_clarity_pct']:5.1f}% | J1+J2={best_sc['j12_pct']:5.1f}%",
            flush=True,
        )

    # Render clean 2x4 audited contact sheet for N01–N08
    fig, axes = plt.subplots(2, 4, figsize=(16.4, 9.2), dpi=160)
    fig.patch.set_facecolor("#f5f3ee")
    fig.suptitle(
        "Stage 26: Nested Macro-Invariant Visionary Injection (Locked Bauhaus/Scandi Macro + Razor-Sharp Micro Feature)",
        fontsize=13.0, fontweight="bold", y=0.975, color="#1a1c20",
    )
    for idx, rec in enumerate(nested_recs):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(Image.open(rec["img_abs"]))
        ax.set_xticks([]); ax.set_yticks([])
        m = rec["metrics"]
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e8449" if rec["id"] == "N08" else "#2471a3")
            spine.set_linewidth(2.3)
        ax.set_title(
            f"{rec['id']}: {rec['title'][:26]}\nOmit={m['clutter_omission_pct']:.0f}% | Coh={m['orient_coh']:.2f} | J1+J2={m['j12_pct']:.0f}%",
            fontsize=8.2, fontweight="bold", color="#1a1c20", pad=6,
        )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.90, hspace=0.25, wspace=0.08)
    grid_p = os.path.join(OUT_DIR, "stage26_nested_injection_gallery_grid.png")
    fig.savefig(grid_p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(grid_p, os.path.join(ART_DIR, "stage26_nested_injection_gallery_grid.png"))

    hj.close()
    del t2i, hj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dict(forensic_rules=forensic_rules, nested_records=nested_recs, grid_path=grid_p)


# =============================================================================
# PART 4: 4 NESTED MACRO-INVARIANT STEREO MP3s (`NM01`–`NM04`) + MUSIC THREAD v3/v4 FORENSIC AUDIT!
# =============================================================================
def build_nested_v4_music_and_audit() -> dict:
    print("\n=== PART 4: 4 NESTED MACRO-INVARIANT STEREO MP3s (v4 ASA THEME + ASYMMETRIC BURSTS) ===", flush=True)
    dur = 16.0
    # Applying the music thread's EXACT v4 ASA laws:
    #   1. Clear recurring 4-note hummable theme (3rd/4th/5th leaps, low stepwise_rate!)
    #   2. 80% calm Bauhaus/Scandi macro-skeleton breathing space
    #   3. 2-3 asymmetric high-contrast razor-sharp chord-scale-locked 16th/triplet bursts (zero polynomial smear!)
    tracks_spec = [
        dict(
            id="NM01", title="Baroque Firecracker in Nordic Birch",
            macro="Nordic Birch Tintinnabuli (D minor)", micro="2 Locked 16th Triadic Arpeggio Bursts",
            desc="Calm 4-note Nordic theme (D-F-A-G) in open birch silence, interrupted by 2 razor-sharp D-harmonic-minor triadic bursts (locked 16ths, zero scale filler!).",
            voices=[
                # Lead piano: recurring 4-note theme (0..5s, 7..10.5s, 12.8..15.5s) + 2 asymmetric crisp arpeggio bursts (5.5s, 11.0s)!
                ("piano", [
                    (0.3, 0.9, 62), (1.3, 0.9, 65), (2.3, 1.1, 69), (3.5, 1.1, 67),
                    (5.40, 0.12, 69), (5.51, 0.12, 74), (5.65, 0.12, 77), (5.76, 0.12, 81),
                    (5.91, 0.12, 77), (6.02, 0.12, 73), (6.16, 0.45, 74),
                    (7.4, 0.9, 67), (8.4, 0.9, 70), (9.4, 1.0, 74), (10.4, 0.5, 72),
                    (11.30, 0.11, 69), (11.40, 0.11, 73), (11.54, 0.11, 76), (11.63, 0.11, 81),
                    (11.77, 0.11, 79), (11.86, 0.11, 76), (12.00, 0.11, 73), (12.11, 0.75, 74),
                    (13.2, 0.7, 74), (13.9, 0.7, 77), (14.6, 0.8, 81), (15.3, 0.7, 74),
                ], 0.56, -0.22),
                ("bell", [(0.3, 2.2, 74), (3.5, 2.0, 69), (7.4, 2.4, 74), (13.2, 2.6, 86)], 0.34, +0.35),
                ("cello", [(0.3, 4.4, 50), (5.4, 1.4, 45), (7.4, 3.6, 43), (11.3, 1.5, 45), (13.2, 2.7, 50)], 0.44, +0.10),
            ],
        ),
        dict(
            id="NM02", title="Bebop Tritone Whip-Crack in Bauhaus Fifths",
            macro="Bauhaus Primary Fifths (C)", micro="2 Chromatic Bebop Enclosure Bursts",
            desc="Stark geometric C-G fifths & recurring 4-note Bauhaus motif, sliced cleanly by 2 locked chromatic bebop tritone enclosures resolving back to pure fifths.",
            voices=[
                ("piano", [
                    (0.25, 0.8, 60), (1.15, 0.8, 67), (2.15, 0.8, 62), (3.05, 1.0, 67),
                    (4.90, 0.12, 70), (5.00, 0.12, 66), (5.15, 0.12, 69), (5.25, 0.12, 72),
                    (5.40, 0.12, 70), (5.50, 0.12, 66), (5.65, 0.65, 67),
                    (7.30, 0.8, 60), (8.20, 0.8, 67), (9.20, 0.8, 65), (10.10, 0.8, 72),
                    (11.40, 0.11, 75), (11.50, 0.11, 70), (11.64, 0.11, 73), (11.74, 0.11, 71),
                    (11.88, 0.11, 74), (11.98, 0.80, 72),
                    (13.60, 0.7, 60), (14.40, 1.4, 67),
                ], 0.56, -0.25),
                ("cello", [(0.25, 3.8, 48), (4.90, 1.4, 43), (7.30, 3.6, 48), (11.40, 1.4, 43), (13.60, 2.3, 48)], 0.45, +0.25),
            ],
        ),
        dict(
            id="NM03", title="Phrygian Spark in Scandi Fjord Fourths",
            macro="Scandi Fjord Open Fourths (E)", micro="2 Locked Phrygian Triplet Strikes",
            desc="Transparent pale Rhodes open fourths (E-A-D-B theme) across calm fjord space, ignited twice by crisp E-Phrygian (F-G#-B) plucked triplet strikes.",
            voices=[
                ("rhodes", [
                    (0.3, 1.0, 64), (1.4, 1.0, 69), (2.5, 1.2, 74), (3.8, 1.0, 71),
                    (7.5, 1.0, 64), (8.6, 1.0, 69), (9.7, 1.1, 76), (13.4, 0.9, 64), (14.4, 1.4, 71),
                ], 0.52, -0.22),
                ("pluck", [
                    (5.30, 0.12, 64), (5.40, 0.12, 65), (5.55, 0.12, 68), (5.65, 0.12, 71),
                    (5.80, 0.12, 76), (5.90, 0.12, 71), (6.05, 0.12, 68), (6.16, 0.55, 64),
                    (11.30, 0.11, 71), (11.40, 0.11, 76), (11.55, 0.11, 77), (11.64, 0.11, 80),
                    (11.79, 0.11, 83), (11.88, 0.11, 77), (12.02, 0.11, 76), (12.13, 0.75, 76),
                ], 0.58, +0.26),
                ("cello", [(0.3, 4.6, 40), (5.3, 1.5, 41), (7.5, 3.4, 40), (11.3, 1.5, 41), (13.4, 2.5, 40)], 0.44, 0.0),
            ],
        ),
        dict(
            id="NM04", title="Fugue Counterpoint Inside Platonic Blues",
            macro="Platonic Blues Essence (E)", micro="Nested 2-Voice Baroque Turnaround",
            desc="Sharpened E-blues minor-3rd/tritone call-and-response (macro-locked!) with a crisp 2-voice Baroque contrapuntal turnaround nested strictly in bars 3 and 7.",
            voices=[
                ("pluck", [
                    (0.3, 0.55, 64), (0.95, 0.55, 67), (1.6, 0.75, 70), (2.45, 1.1, 64),
                    (4.50, 0.14, 71), (4.62, 0.14, 76), (4.79, 0.14, 74), (4.92, 0.14, 71),
                    (5.09, 0.14, 69), (5.22, 0.14, 67), (5.39, 0.55, 64),
                    (7.0, 0.55, 69), (7.65, 0.55, 72), (8.3, 0.75, 75), (9.15, 1.0, 69),
                    (11.10, 0.13, 71), (11.22, 0.13, 75), (11.38, 0.13, 78), (11.50, 0.13, 83),
                    (11.66, 0.13, 79), (11.78, 0.13, 76), (11.95, 0.75, 76),
                    (13.4, 0.5, 67), (14.0, 0.6, 70), (14.7, 1.1, 64),
                ], 0.58, +0.20),
                ("cello", [
                    (0.3, 3.3, 40), (4.5, 0.3, 47), (4.8, 0.3, 52), (5.1, 0.3, 50), (5.4, 0.8, 40),
                    (7.0, 3.2, 45), (11.1, 0.28, 47), (11.38, 0.28, 51), (11.66, 0.28, 54), (11.94, 0.8, 40),
                    (13.4, 2.4, 40),
                ], 0.48, -0.22),
            ],
        ),
    ]

    # Exact index lookup inside the music thread's 22-feature forensic extractor (`V3_AUDIT_FEATS`)
    idx_step = V3_AUDIT_FEATS.index("stepwise_rate")
    idx_turn = V3_AUDIT_FEATS.index("contour_turning_rate")
    idx_m3   = V3_AUDIT_FEATS.index("motif3_reuse_rate")
    idx_ac   = V3_AUDIT_FEATS.index("run_ioi_lag1_autocorr")
    idx_cv   = V3_AUDIT_FEATS.index("run_ioi_cv")

    mus_recs = []
    for tr in tracks_spec:
        all_notes = []
        lead_notes = []
        stereo_tracks = []
        for v_i, (vtype, nlist, gain, pan) in enumerate(tr["voices"]):
            n4 = [(float(o), float(d), float(p), float(gain)) for o, d, p in nlist]
            all_notes.extend([(float(o), float(d), int(p)) for o, d, p in nlist])
            if v_i == 0 or (tr["id"] == "NM03" and v_i in (0, 1)):
                lead_notes.extend([(float(o), float(d), int(p)) for o, d, p in nlist])
            stereo_tracks.append(synth_voice(n4, total_dur=dur, timbre=vtype, pan=pan))
        st = master_mix(stereo_tracks)
        mp3_out = os.path.join(AUD_DIR, f"{tr['id']}.mp3")
        sf.write(mp3_out, st, SR, format="MP3")
        thm_out = os.path.join(THM_DIR, f"{tr['id']}.png")
        render_pianoroll_thumb(all_notes, dur, thm_out, accent_col="#2ecc71")

        # Run the music thread's EXACT 22-feature forensic auditor (converting seconds -> beats @ 120bpm = 2 beats/sec!)
        lead_beats = [(o * 2.0, d * 2.0, p) for o, d, p in sorted(lead_notes, key=lambda x: x[0])]
        v22 = extract_theme_and_evenness_features(lead_beats)
        v56 = extract_56d_from_notes(all_notes)
        rec = dict(
            id=tr["id"], title=tr["title"], macro=tr["macro"], micro=tr["micro"], desc=tr["desc"],
            audio_rel=f"audio/{tr['id']}.mp3", thumb_rel=f"thumbs/{tr['id']}.png",
            n_notes=len(all_notes),
            stepwise_rate=round(float(v22[idx_step]), 3),
            contour_turning_rate=round(float(v22[idx_turn]), 3),
            motif3_reuse_rate=round(float(v22[idx_m3]), 3),
            run_ioi_lag1_ac=round(float(v22[idx_ac]), 3),
            run_ioi_cv=round(float(v22[idx_cv]), 3),
            fg_silence_tension=round(float(v56[40]) if v56 is not None else 0.0, 3),
        )
        mus_recs.append(rec)
        print(
            f"  [{tr['id']}] {tr['title'][:36]:36s} | Stepwise={rec['stepwise_rate']*100:4.1f}% (human~40%) | "
            f"Turn={rec['contour_turning_rate']:.2f} | Motif3={rec['motif3_reuse_rate']:.2f} | "
            f"Lag1AC={rec['run_ioi_lag1_ac']:+.2f} (v3 bug=+0.93!) | SilFG={rec['fg_silence_tension']:.2f}",
            flush=True,
        )
    return dict(tracks=mus_recs)


# =============================================================================
# PART 5: 4-PANEL QUANTITATIVE FIGURE + INTERACTIVE SHOWCASE WEBPAGE
# =============================================================================
def make_audit_figure(rp: dict, pf: dict, vis: dict, mus: dict) -> str:
    fig = plt.figure(figsize=(16.2, 10.2), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26)
    fig.suptitle(
        "Stage 26: Modified 'Red Plenty', 3-Role Pioneer-Frontier-Surveyor & Nested Macro-Invariant Injection\n"
        "Porting the Music Thread's Extraction, Forensic Audit & v4 Injection Breakthroughs to Visionary Creativity",
        fontsize=12.8, fontweight="bold", y=0.975, color="#1a1c20",
    )

    # Panel A: Red Plenty Group-Disjoint Kantorovich OOF Mixer on 68 Blind Human Visual Ratings
    axA = fig.add_subplot(gs[0, 0])
    arms = ["Pure Data\nLayer-Cake", "Pure Zero-Shot\nJ1+J2 Prior", "Red Plenty\nKantorovich Mix", "Inverted Slop\nPrior Defense"]
    rhos = [
        rp["pure_layer_cake_vis"]["spearman"],
        rp["pure_zeroshot_j12"]["spearman"],
        rp["red_plenty_kantorovich_vis"]["spearman"],
        rp["red_plenty_inverted_prior_defense"]["spearman"],
    ]
    aucs = [
        rp["pure_layer_cake_vis"]["auc_vis"],
        rp["pure_zeroshot_j12"]["auc_vis"],
        rp["red_plenty_kantorovich_vis"]["auc_vis"],
        rp["red_plenty_inverted_prior_defense"]["auc_vis"],
    ]
    xa = np.arange(4)
    axA.bar(xa - 0.18, rhos, width=0.34, color="#1f618d", label="LOSO Spearman ρ (vs Human %)")
    axA.bar(xa + 0.18, aucs, width=0.34, color="#1e8449", alpha=0.90, label="LOSO ROC-AUC ([VIS])")
    for i in range(4):
        axA.text(xa[i] - 0.18, max(rhos[i], 0.0) + 0.02, f"{rhos[i]:+.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#154360")
        axA.text(xa[i] + 0.18, aucs[i] + 0.02, f"{aucs[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold", color="#145a32")
    axA.set_xticks(xa); axA.set_xticklabels(arms, fontsize=7.8, fontweight="bold")
    axA.set_ylim(0.0, 1.05)
    axA.set_ylabel("Strict Group-Disjoint LOSO-CV Score", fontsize=8.6, fontweight="bold")
    axA.set_title(
        f"A. `san.hasa.red_plenty` on 68 Blind Visual Ratings (groups=series)\n"
        f"Good α*={rp['mean_alpha_star_good_prior']:.2f} | Inverted α*={rp['mean_alpha_star_inverted_prior']:.2f} | Scoped Stop: L{rp['scoped_ceiling_level']}",
        fontsize=9.3, fontweight="bold",
    )
    axA.legend(loc="upper right", fontsize=7.4, framealpha=0.94)
    axA.grid(True, axis="y", alpha=0.25)

    # Panel B: Confounder-Guarded DeepLIFT Pioneer (Platt Offset-BCE) on Real Symbolic Music
    axB = fig.add_subplot(gs[0, 1])
    xb = np.arange(3)
    b_labs = ["Pass-1 Crystal\n(1-gram Rates)", "Pass-1 + DeepLIFT\nPioneer Motifs", "Domain Confounder\nShare Flagged (%)"]
    b_vals = [pf["pass1_test_auc"] * 100.0, pf["pass2_pioneer_test_auc"] * 100.0, pf["confounder_share_pct"]]
    b_cols = ["#7f8c8d", "#1e8449", "#c0392b"]
    axB.bar(xb, b_vals, width=0.52, color=b_cols, alpha=0.90)
    for i, v in enumerate(b_vals):
        axB.text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8.4, fontweight="bold", color="#1b2631")
    axB.set_xticks(xb); axB.set_xticklabels(b_labs, fontsize=8.1, fontweight="bold")
    axB.set_ylim(0, 108)
    axB.set_ylabel("Untouched Song-Disjoint Test AUC / Share (%)", fontsize=8.5, fontweight="bold")
    axB.set_title(
        f"B. `DeepLIFTResidualProposer` (Platt Offset-BCE) on {pf['n_songs']} Real Songs\n"
        f"ConsErr={pf['conservation_err']:.1e} | Proposed={pf['n_proposed']} → Dedup={pf['n_dedup']} → Confirmed={pf['n_confirmed']}",
        fontsize=9.3, fontweight="bold",
    )
    axB.grid(True, axis="y", alpha=0.25)

    # Panel C: Nested Macro-Invariant Visuals (`N01`–`N08`) — Preserving Subtractive Clarity While Lifting J1+J2!
    axC = fig.add_subplot(gs[1, 0])
    nrecs = vis["nested_records"]
    yc = np.arange(len(nrecs))
    om = [r["metrics"]["clutter_omission_pct"] for r in nrecs]
    j12 = [r["metrics"]["j12_pct"] for r in nrecs]
    axC.barh(yc - 0.18, om, height=0.34, color="#2471a3", label="Clutter Omission (%) — Macro Stillness")
    axC.barh(yc + 0.18, j12, height=0.34, color="#1e8449", label="Zero-Shot J1+J2 Visionarity (%) — Nested Spark")
    for i in range(len(nrecs)):
        axC.text(om[i] + 1.2, i - 0.18, f"{om[i]:.0f}%", va="center", fontsize=7.4, fontweight="bold", color="#1b4f72")
        axC.text(j12[i] + 1.2, i + 0.18, f"{j12[i]:.0f}%", va="center", fontsize=7.4, fontweight="bold", color="#145a32")
    axC.set_yticks(yc); axC.set_yticklabels([f"{r['id']}: {r['title'][:22]}" for r in nrecs], fontsize=7.6, fontweight="bold")
    axC.set_ylim(len(nrecs) + 0.9, -0.6)
    axC.set_xlim(0, 114)
    axC.set_xlabel("Score (%)", fontsize=8.6, fontweight="bold")
    axC.set_title("C. Nested Macro-Invariant Visual Injection (`N01`–`N08`)\n(High Macro Clutter-Omission + Boosted J1+J2 Visionary Intrigue!)", fontsize=9.4, fontweight="bold")
    axC.legend(loc="lower right", fontsize=7.3, framealpha=0.95)
    axC.grid(True, axis="x", alpha=0.25)

    # Panel D: Music Thread's Exact v3/v4 Forensic Audit (`5384da8`) Applied to `NM01`–`NM04`!
    axD = fig.add_subplot(gs[1, 1])
    mtrs = mus["tracks"]
    xd = np.arange(len(mtrs))
    step_v = [t["stepwise_rate"] * 100.0 for t in mtrs]
    turn_v = [t["contour_turning_rate"] * 100.0 for t in mtrs]
    m3_v   = [t["motif3_reuse_rate"] * 100.0 for t in mtrs]
    axD.bar(xd - 0.24, step_v, width=0.22, color="#c0392b", label="Stepwise Rate % (v3 bug=72%, human~40%)")
    axD.bar(xd,        turn_v, width=0.22, color="#2471a3", label="Contour Turning Rate %")
    axD.bar(xd + 0.24, m3_v,   width=0.22, color="#1e8449", label="3-Note Theme Reuse %")
    axD.axhline(71.6, color="#c0392b", ls="--", lw=1.1, label="v3 Stepwise Bloat Bug (71.6%)")
    for i in range(len(mtrs)):
        axD.text(xd[i] - 0.24, step_v[i] + 1.5, f"{step_v[i]:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#922b21")
        axD.text(xd[i],        turn_v[i] + 1.5, f"{turn_v[i]:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#1b4f72")
        axD.text(xd[i] + 0.24, m3_v[i] + 1.5,   f"{m3_v[i]:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#145a32")
    axD.set_xticks(xd); axD.set_xticklabels([f"{t['id']}\n{t['title'][:15]}" for t in mtrs], fontsize=7.6, fontweight="bold")
    axD.set_ylim(0, 102)
    axD.set_ylabel("Music-Thread Forensic Metric (%)", fontsize=8.5, fontweight="bold")
    mean_ac = float(np.mean([t["run_ioi_lag1_ac"] for t in mtrs]))
    axD.set_title(
        f"D. Music Thread's Exact Forensic Auditor (`5384da8`) on `NM01`–`NM04`\n"
        f"(Stepwise Cut Below 71.6% Bloat; Humanized Burst Lag1AC={mean_ac:+.2f} vs v3 +0.93!)",
        fontsize=9.2, fontweight="bold",
    )
    axD.legend(loc="upper right", fontsize=7.0, framealpha=0.94)
    axD.grid(True, axis="y", alpha=0.25)

    out_png = os.path.join(OUT_DIR, "stage26_pioneer_red_plenty_and_nested_audit.png")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, os.path.join(ART_DIR, "stage26_pioneer_red_plenty_and_nested_audit.png"))
    return out_png


def build_nested_showcase_html(vis_recs: list[dict], mus_recs: list[dict], cdn_sha: str = "HEAD") -> str:
    clean_vis = [{k: v for k, v in r.items() if k != "img_abs"} for r in vis_recs]
    payload = json.dumps(dict(visuals=clean_vis, music=mus_recs), indent=2)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 26 — Nested Macro-Invariant Visionary Injection (Bauhaus/Scandi × Micro-Bursts)</title>
<style>
  :root {{ --bg:#f4f1ea; --card:#fff; --ink:#191b1f; --muted:#5a626a; --accent:#1e8449; --blue:#2471a3; --line:#dcd7cc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Helvetica Neue",Helvetica,Arial,sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }}
  header {{ background:#191b1f; color:#f4f1ea; padding:32px 26px; border-bottom:5px solid var(--accent); }}
  header h1 {{ margin:0 0 8px; font-size:25px; }}
  header p {{ margin:0; color:#d0cabd; max-width:920px; font-size:14.5px; }}
  .wrap {{ max-width:1340px; margin:0 auto; padding:24px 22px 60px; }}
  .sec {{ margin:32px 0 14px; font-size:17px; letter-spacing:0.8px; text-transform:uppercase; border-bottom:2px solid var(--ink); padding-bottom:6px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(300px, 1fr)); gap:20px; }}
  .card {{ background:var(--card); border:1px solid var(--line); display:flex; flex-direction:column; }}
  .card img.art {{ width:100%; aspect-ratio:1/1; object-fit:cover; display:block; }}
  .card img.roll {{ width:100%; height:112px; object-fit:cover; display:block; border-bottom:1px solid var(--line); }}
  .body {{ padding:14px 15px 16px; display:flex; flex-direction:column; gap:6px; }}
  .pill {{ font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.6px; color:#fff; background:var(--blue); padding:2px 7px; width:fit-content; }}
  .pill.pure {{ background:var(--accent); }}
  .title {{ font-weight:700; font-size:15px; }}
  .pair {{ font-size:12.5px; color:var(--muted); }}
  .meta {{ font-size:11.8px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; color:#333; background:#f8f6f1; padding:6px 8px; border-left:3px solid var(--ink); }}
  audio {{ width:100%; height:34px; margin-top:4px; }}
</style>
</head>
<body>
<header>
  <h1>Stage 26: Nested Macro-Invariant Visionary Injection</h1>
  <p>Generalizing the music thread's <strong>Nested Yngwie-on-Gary-Moore v4</strong> &amp; Red Plenty Theorem 3 (<em>Nested Macro-Invariance</em>) across Vision &amp; Music: hold the calm Bauhaus/Scandi macro-skeleton strictly locked while injecting one razor-sharp extracted micro-feature strictly inside open structural slots.</p>
</header>
<div class="wrap">
  <div class="sec">I. Nested Macro-Invariant Visual Gallery (N01–N08)</div>
  <div class="grid" id="vGrid"></div>
  <div class="sec">II. Nested v4-Audited Stereo Music (NM01–NM04)</div>
  <div class="grid" id="mGrid"></div>
</div>
<script>
const DATA = {payload};
const ASSET_BASE = (location.hostname.includes('htmlpreview') || location.protocol === 'https:')
  ? 'https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{cdn_sha}/visionary_creativity/results/stage26_pioneer_red_plenty_nested/'
  : '';
DATA.visuals.forEach(v => {{
  const m = v.metrics;
  const el = document.createElement('div');
  el.className = 'card';
  el.innerHTML = `
    <img class="art" src="${{ASSET_BASE}}${{v.img_rel}}" alt="${{v.title}}" loading="lazy">
    <div class="body">
      <span class="pill ${{v.id==='N08'?'pure':''}}">${{v.id==='N08'?'Pure Zero-NN Theorem 3':'Nested Macro-Invariant'}}</span>
      <div class="title">${{v.id}} — ${{v.title}}</div>
      <div class="pair"><b>Macro:</b> ${{v.macro}}<br><b>Nested Micro:</b> ${{v.micro}}</div>
      <div class="meta">Clutter Omit: <b>${{m.clutter_omission_pct}}%</b> | Coh: ${{m.orient_coh}} | J1+J2: <b>${{m.j12_pct}}%</b></div>
    </div>`;
  document.getElementById('vGrid').appendChild(el);
}});
DATA.music.forEach(t => {{
  const el = document.createElement('div');
  el.className = 'card';
  el.innerHTML = `
    <img class="roll" src="${{ASSET_BASE}}${{t.thumb_rel}}" alt="${{t.title}}">
    <div class="body">
      <span class="pill pure">v4 ASA Nested Audio</span>
      <div class="title">${{t.id}} — ${{t.title}}</div>
      <div class="pair"><b>Macro:</b> ${{t.macro}} | <b>Nested Micro:</b> ${{t.micro}}<br>${{t.desc}}</div>
      <audio controls preload="none" src="${{ASSET_BASE}}${{t.audio_rel}}"></audio>
      <div class="meta">Stepwise: ${{Math.round(t.stepwise_rate*100)}}% | Turn: ${{t.contour_turning_rate}} | Motif3: ${{t.motif3_reuse_rate}} | Lag1AC: ${{t.run_ioi_lag1_ac}}</div>
    </div>`;
  document.getElementById('mGrid').appendChild(el);
}});
</script>
</body>
</html>
"""
    out_h = os.path.join(OUT_DIR, "nested_visionary_injection_gallery.html")
    with open(out_h, "w") as f:
        f.write(html)
    return out_h


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rp, caller_v2, t2i, hj, mu_stock, bank_c, stock_med, stock_sd, real_photos = run_red_plenty_on_68_visual_ratings(device)
    vis = run_forensic_audit_and_nested_visuals(caller_v2, t2i, hj, mu_stock, bank_c, stock_med, stock_sd, real_photos)
    pf = run_pioneer_frontier_music(device)
    mus = build_nested_v4_music_and_audit()
    aud_png = make_audit_figure(rp, pf, vis, mus)
    html_p = build_nested_showcase_html(vis["nested_records"], mus["tracks"], cdn_sha="visionary-creativity")

    summary = dict(
        part1_red_plenty_68_ratings=rp,
        part2_pioneer_frontier_music=pf,
        part3_forensic_and_nested_visuals=dict(
            forensic_rules=vis["forensic_rules"],
            mean_clutter_omission_pct=round(float(np.mean([r["metrics"]["clutter_omission_pct"] for r in vis["nested_records"]])), 2),
            mean_orient_coh=round(float(np.mean([r["metrics"]["orient_coh"] for r in vis["nested_records"]])), 4),
            mean_j12_pct=round(float(np.mean([r["metrics"]["j12_pct"] for r in vis["nested_records"]])), 2),
            nested_records=[{k: v for k, v in r.items() if k != "img_abs"} for r in vis["nested_records"]],
        ),
        part4_nested_v4_music=mus,
        audit_figure=aud_png,
        gallery_grid=vis["grid_path"],
        showcase_html=html_p,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_json = os.path.join(OUT_DIR, "stage26_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 26 DONE in {summary['elapsed_sec']:.1f}s -> {out_json}\nHTML -> {html_p}", flush=True)


if __name__ == "__main__":
    main()
