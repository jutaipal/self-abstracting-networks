#!/usr/bin/env python3
"""
Renders the remaining 4 landmark excerpts of the Mixer Solution Space (Clean 44.1 kHz Studio DSP,
zero tanh, zero comb) and records exact side-by-side `Baseline E2E` vs. `KI-1 Bounded Autoseed EKI`
predictions for ALL 8 excerpts to power the interactive Solution Space Atlas website!
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTOSEED_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
SCALE_HIER_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy"
for p in (SCALE_HIER_ROOT, REPO_ROOT, AUTOSEED_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import autoseed_graph.layer_cake  # noqa: F401
from signed_recursive_autoseed.asa_clean_audio_fix_and_ab import (
    SR, clean_master_save, render_clean_concert_44k,
)
from signed_recursive_autoseed.digdug_v2_classical_and_guitar_heroes_pwm_layer_cake import wav_file_to_mp3
from signed_recursive_autoseed.solve_mixer_solution_space_pilot import (
    C_DIM, DEVICE, L_FULL, CleanConv1DE2E, load_song_corpora, splice_mix,
    tokens_to_concert_events, tokens_to_tensor,
)
from signed_recursive_autoseed.verify_mixer_knowledge_injection_theory import (
    autoseed_bounded_density_vec, discover_autoseed_3mer_vocab,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "mixer_solution_space_pilot")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
MP3_DIR = os.path.join(OUT_DIR, "mp3s")


def main():
    t0 = time.time()
    train_songs, test_songs = load_song_corpora()
    vocab = discover_autoseed_3mer_vocab(train_songs, top_k_per_cls=24)

    # Re-fit identical Baseline E2E & KI-1 Bounded Autoseed EKI (deterministic seed=164)
    def _sample_tks(songs_by_cls, n_per_cls, seed):
        r = np.random.default_rng(seed)
        tks, ys = [], []
        for c in (0, 1, 2):
            pool = songs_by_cls[c]
            for _ in range(n_per_cls):
                _, tk = pool[int(r.integers(0, len(pool)))]
                s0 = 0 if len(tk) <= L_FULL else int(r.integers(0, len(tk) - L_FULL + 1))
                tks.append(tk[s0:s0 + L_FULL]); ys.append(c)
        return tks, np.array(ys, dtype=np.int64)

    tr_tks, y_tr = _sample_tks(train_songs, 900, 164)
    X_tr = np.stack([tokens_to_tensor(t) for t in tr_tks])
    F_tr_raw = np.stack([autoseed_bounded_density_vec(t, vocab) for t in tr_tks])
    sc_eki = StandardScaler().fit(F_tr_raw)
    F_tr = sc_eki.transform(F_tr_raw).astype(np.float32)

    torch.manual_seed(164)
    net_e2e = CleanConv1DE2E(in_ch=C_DIM, n_filters=36, n_classes=3, length=L_FULL).to(DEVICE)
    opt_e = torch.optim.AdamW(net_e2e.parameters(), lr=2.5e-3, weight_decay=2e-3)
    sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=34)
    dl_e = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=96, shuffle=True)
    net_e2e.train()
    for _ in range(34):
        for xb, yb in dl_e:
            opt_e.zero_grad(); F.cross_entropy(net_e2e(xb.to(DEVICE)), yb.to(DEVICE)).backward(); opt_e.step()
        sch_e.step()
    net_e2e.eval()
    clf_ki1 = LogisticRegression(C=0.25, max_iter=1500).fit(F_tr, y_tr)

    @torch.no_grad()
    def _eval_pair(tk: np.ndarray):
        pe = F.softmax(net_e2e(torch.from_numpy(tokens_to_tensor(tk)[None]).to(DEVICE)), dim=-1).cpu().numpy()[0]
        pk = clf_ki1.predict_proba(sc_eki.transform(autoseed_bounded_density_vec(tk, vocab)[None]))[0]
        return [round(float(v), 3) for v in pe], [round(float(v), 3) for v in pk]

    # Build the 4 new landmark sequences strictly from untouched TEST songs!
    moz_pool = [tk for _, tk in test_songs[0]]
    viv_pool = [tk for _, tk in test_songs[1]]
    arc_scored = sorted(
        [(_eval_pair(tk[:L_FULL])[0][2], nm, tk) for nm, tk in test_songs[2] if len(tk) >= L_FULL],
        key=lambda x: -x[0],
    )
    top_arc_tk = arc_scored[0][2]
    moz_base = next((mp[:L_FULL].copy() for mp in moz_pool if _eval_pair(mp[:L_FULL])[0][0] > 0.78), moz_pool[0][:L_FULL].copy())
    viv_base = viv_pool[0][:L_FULL].copy()

    # Exact 50/50 Similar (Mozart <-> Vivaldi, B=8)
    rng = np.random.default_rng(777)
    sim_50_mv, _ = splice_mix({0: moz_base, 1: viv_base, 2: top_arc_tk}, (0.50, 0.50, 0.00), 8, rng)

    # Exact 50% High-Attr Arcade vs 50% Stealth Low-Attr Arcade (identical 50/50 physical note count!)
    phi_arc, _ = net_e2e.exact_deeplift_rescale(torch.from_numpy(tokens_to_tensor(top_arc_tk[:L_FULL])[None]).to(DEVICE), target_class=2)
    ranked_arc = sorted([(float(phi_arc[0, i:i + 8].sum()), top_arc_tk[i:i + 8].copy()) for i in range(L_FULL - 8)], key=lambda x: x[0])
    high_50 = moz_base.copy()
    stealth_50 = moz_base.copy()
    for k, pos in enumerate([4, 20, 36, 52]):
        high_50[pos:pos + 8]    = ranked_arc[-(k + 1)][1]
        stealth_50[pos:pos + 8] = ranked_arc[k][1]

    new_specs = [
        ("05_anchor_pure_mozart_heldout",      "Pure Anchor: Held-Out Mozart (100% Classical)",             moz_base,   126.0, "acoustic_grand_piano", "acoustic_grand_piano"),
        ("06_similar_50_50_mozart_vivaldi",    "Similar Midpoint: 50% Mozart + 50% Vivaldi (B=8)",          sim_50_mv,  130.0, "harpsichord",          "acoustic_grand_piano"),
        ("07_distinct_50_50_high_attr_arcade", "Distinct 50/50 (High-DeepLIFT Arcade + Mozart)",            high_50,    128.0, "harpsichord",          "acoustic_grand_piano"),
        ("08_distinct_50_50_stealth_arcade",   "Distinct 50/50 STEALTH (Low-DeepLIFT Arcade + Mozart!)",    stealth_50, 128.0, "harpsichord",          "acoustic_grand_piano"),
    ]
    out_meta = []
    for tag, title, tk, bpm, rh, lh in new_specs:
        pe, pk = _eval_pair(tk)
        evs = tokens_to_concert_events(tk, start_pitch=67)
        max_qb = max(e[0] + e[1] for e in evs)
        ns = int((max_qb + 3.0) * (60.0 / bpm) * SR)
        st = render_clean_concert_44k(evs, ns, bpm, rh, lh, reverb_wet=0.26, seed=88)
        wp, mp = os.path.join(WAV_DIR, f"{tag}.wav"), os.path.join(MP3_DIR, f"{tag}.mp3")
        m_out = clean_master_save(st, wp, target_peak=0.89, gentle_glue=False)
        wav_file_to_mp3(wp, mp)
        dur = round(len(m_out) / float(SR), 2)
        out_meta.append(dict(tag=tag, title=title, dur_s=dur, e2e_probs=pe, ki1_probs=pk, mp3=f"mp3s/{tag}.mp3"))
        print(f"  Rendered {tag:38s} ({dur:4.1f}s) | E2E={pe} | KI-1 Autoseed={pk}", flush=True)

    with open(os.path.join(OUT_DIR, "atlas_extra_excerpts.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), excerpts=out_meta), f, indent=2)
    print(f"DONE ({round(time.time() - t0, 1)}s)!", flush=True)


if __name__ == "__main__":
    main()
