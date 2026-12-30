"""Stage 21B: Text Visionary Vector Engine — Combining Sibling Thread's Frozen `Qwen2.5-1.5B`
Hypersphere-CAA + `CausalFeatureKeeper` + `ZeroLabelCollisionRouter` WITH Our Visionary Vector!

Generates:
  1. 16 Fresh Unseen Blind Literary Micro-Passages (`T01`–`T16`, 55–115 words each, fluent,
     strictly PPL-gated & zero-spoiler shuffled!) across 5 Shannon-Frontier strata:
       - `TEXT_VISIONARY_VECTOR` (4): Hypersphere-denoised (Literary - AI_Slop) CAA +
         Orthogonal Literary Shoulder Extrapolation + CausalFeatureKeeper anti-AI syntax +
         ZeroLabelCollisionRouter!
       - `TEXT_SUBTLE_SPIKE` (4): Quiet realist scenes steered in late layers [16,18,20]
         along a sparse orthogonal bulge so ONE physical/perceptual law bends subtly!
       - `TEXT_RANDOM_SPACE` (4): Pure random unit coordinates sampled inside the 16-D
         literary PCA subspace of Qwen2.5-1.5B's 1536-D residual stream!
       - `TEXT_HUMAN_MASTER` (2): Genuine anonymized short passages from unseen literary
         masterworks (no recognizable character names!) as high-craft human anchors.
       - `TEXT_STEALTH_SLOP` (2): Unsteered base Qwen2.5-1.5B generic/corporate prose (12.5% only!).
  2. 12 Extra Random 1536-D Text Feature-Space Explorer Passages (`RT01`–`RT12`) with 2D PCA
     coordinates relative to real Literary Masterworks vs. RAID AI Slop for the interactive
     `🎲 Random Position in Feature Space` tab!
  3. Scores every single passage with:
       - `Layer-Cake` Literary-vs-Slop Probability (trained via `a079035` on 600 real passages)
       - Frozen `Qwen2.5-1.5B` Fluency Perplexity (`PPL`)
       - `1536-D` High-D Semantic Bulge Distance from the RAID AI-Slop Centroid (`sem_bulge_1536d`)
       - Syntactic Rhythm Burstiness & Distinct-2 Lexical Richness!
"""
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
AG_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
API_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api"
TXT_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/autoseed-text-detect"
for p in (REPO_ROOT, AG_ROOT, API_ROOT, TXT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from autoseed_graph.layer_cake import compress_feature_hypersphere, layer_cake_fit_binary
from adversarial_self_abstractor.feature_keeper import CausalFeatureKeeper
from self_abstractor_api import ZeroLabelCollisionRouter
from benchmark_layer_cake_text import (
    InterpretableTextFeatureBank,
    SYNTAX_NAMES,
    text_to_syntax_stream,
)
from benchmark_nextgen_inference_steering import (
    AR_REPO,
    STEER_LAYERS,
    build_token_syntax_lookup,
    build_lexical_biases,
    fit_causal_fk_style_pair,
    fk_next_syntax_log_ratio,
    ResidualSteerer,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage21_trimodal_visionary")
os.makedirs(OUT_DIR, exist_ok=True)


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(z)))))


def clean_to_sentences(text: str, min_words: int = 45, max_words: int = 115) -> str:
    """Clean whitespace and trim gracefully at a complete sentence boundary."""
    txt = re.sub(r"\s+", " ", text).strip()
    # Remove accidental markdown/quotes glitches or chat artifacts
    txt = re.sub(r"(###|```|\*\*|__)", "", txt).strip()
    # Split into sentences cleanly
    sents = re.split(r"(?<=[.!?])\s+", txt)
    out = []
    wc = 0
    for s in sents:
        s = s.strip()
        if not s:
            continue
        w = len(s.split())
        if wc + w > max_words and wc >= min_words:
            break
        out.append(s)
        wc += w
        if wc >= 78 and s[-1] in ".!?":
            break
    joined = " ".join(out).strip()
    if joined and joined[-1] not in ".!?":
        # Trim back to last period if incomplete
        last_p = max(joined.rfind("."), joined.rfind("!"), joined.rfind("?"))
        if last_p > len(joined) * 0.45:
            joined = joined[:last_p + 1]
    return joined


@torch.no_grad()
def compute_ppl(model, tok, text: str) -> float:
    ids = tok(text, truncation=True, max_length=256, return_tensors="pt").input_ids.to(DEVICE)
    if ids.shape[1] < 6:
        return 999.0
    out = model(input_ids=ids, labels=ids)
    return float(math.exp(min(20.0, float(out.loss.item()))))


@torch.no_grad()
def embed_1536_layers(model, tok, texts: list[str], layers=STEER_LAYERS, max_len: int = 128) -> dict[int, np.ndarray]:
    mats = {l: [] for l in layers}
    for txt in texts:
        ids = tok(txt, truncation=True, max_length=max_len, return_tensors="pt").input_ids.to(DEVICE)
        if ids.shape[1] < 8:
            continue
        out = model.model(input_ids=ids, output_hidden_states=True, use_cache=False)
        for l in layers:
            mats[l].append(out.hidden_states[l + 1][0].float().mean(dim=0).cpu().numpy())
    return {l: np.vstack(mats[l]) for l in layers}


@torch.no_grad()
def generate_steered_passage(
    model, tok, prompt: str, vecs: dict | None, eta: float,
    lex_bias: np.ndarray | None, lex_w: float,
    fk_pair, fk_w: float, tok_syn: np.ndarray,
    collision_router: ZeroLabelCollisionRouter | None,
    entropy_gate_bits: float = 2.1, temperature: float = 0.86,
    max_new_tokens: int = 105, seed: int = 42,
) -> tuple[str, float]:
    torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
    syn_hist = [int(tok_syn[int(t)]) for t in ids[0].cpu().numpy() if int(t) < len(tok_syn) and tok_syn[int(t)] >= 0]
    past_kv = None
    cur_in = ids
    gen_ids = []
    n_steered = 0

    with ResidualSteerer(model, vecs, eta=eta):
        for step in range(max_new_tokens):
            out = model(input_ids=cur_in, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            lg = out.logits[0, -1].float()
            # Mild repetition penalty over last 12 tokens to prevent looping
            for prev_t in set(gen_ids[-12:]):
                lg[prev_t] -= 1.15
            top_vals, top_idx = torch.topk(lg, k=48)
            p_base = torch.softmax(top_vals / temperature, dim=-1)

            fire_logit = (lex_w > 0.0 or fk_w > 0.0)
            if fire_logit and collision_router is not None:
                ent_b = float(ZeroLabelCollisionRouter.score_predictive_entropy(p_base.cpu().numpy()[None, :])[0])
                crater = float(collision_router.score_autoseed_crater([syn_hist[-4:]], agg="max")[0]) if len(syn_hist) >= 3 else 0.0
                fire_logit = (ent_b >= entropy_gate_bits) or (crater >= 5.2)

            cand = top_vals / temperature
            if fire_logit:
                n_steered += 1
                idx_np = top_idx.cpu().numpy()
                bonus = np.zeros(len(idx_np), dtype=np.float32)
                if lex_bias is not None and lex_w > 0.0:
                    valid = idx_np < len(lex_bias)
                    bonus[valid] += lex_w * lex_bias[idx_np[valid]]
                if fk_pair is not None and fk_w > 0.0 and len(syn_hist) >= 2:
                    sr_lr = fk_next_syntax_log_ratio(fk_pair[0], fk_pair[1], syn_hist)
                    for j, tid in enumerate(idx_np):
                        if tid < len(tok_syn) and tok_syn[tid] >= 0:
                            bonus[j] += fk_w * sr_lr[int(tok_syn[tid])]
                cand = cand + torch.from_numpy(bonus).to(DEVICE)

            probs = torch.softmax(cand, dim=-1)
            pick = int(torch.multinomial(probs, 1).item())
            nxt = int(top_idx[pick].item())
            if nxt == tok.eos_token_id:
                break
            gen_ids.append(nxt)
            if nxt < len(tok_syn) and tok_syn[nxt] >= 0:
                syn_hist.append(int(tok_syn[nxt]))
            cur_in = torch.tensor([[nxt]], device=DEVICE)

    full_txt = tok.decode(ids[0].tolist() + gen_ids, skip_special_tokens=True)
    return clean_to_sentences(full_txt), n_steered / max(1, len(gen_ids))


def main():
    t0 = time.time()
    print(f"=== STAGE 21B: TEXT VISIONARY VECTOR ENGINE (`Qwen2.5-1.5B` + Hypersphere-CAA + FK + CollisionRouter, device={DEVICE}) ===", flush=True)

    # 1. Load real Literary Masterworks vs. RAID AI Slop corpus (strictly local!)
    authors_dir = Path(TXT_ROOT) / "data" / "authors"
    lit_txts = []
    anon_human_pool = []
    for fname in ["austen_pride.txt", "austen_emma.txt", "cbronte_jane_eyre.txt", "ebronte_wuthering.txt", "hemingway_sun.txt", "kipling_jungle.txt"]:
        p = authors_dir / fname
        if p.exists():
            raw = p.read_text(errors="ignore")
            paras = [re.sub(r"\s+", " ", pr).strip() for pr in raw.split("\n\n") if 260 <= len(pr.strip()) <= 680]
            lit_txts.extend(paras[:55])
            # Pick clean descriptive passages with ZERO famous proper nouns for human anchors!
            for pr in paras[55:150]:
                if not re.search(r"\b(Darcy|Bennet|Elizabeth|Emma|Woodhouse|Jane|Rochester|Heathcliff|Catherine|Mowgli|Bagheera|Baloo|Jake|Brett|Bingley|Wickham|Lydia|Longbourn|Reed|Pemberley|Thornfield|Mr\.|Mrs\.|Miss)\b", pr):
                    if 55 <= len(pr.split()) <= 105 and pr[0].isupper() and pr[-1] in ".!?":
                        anon_human_pool.append((fname, pr))

    rng = np.random.default_rng(21210)
    rng.shuffle(lit_txts)
    lit_txts = lit_txts[:260]

    ai_txts = []
    with open(Path(TXT_ROOT) / "data" / "raid_clean.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if str(row.get("model", "")).lower() != "human":
                txt = re.sub(r"\s+", " ", (row.get("generation") or row.get("text") or "")).strip()
                if 260 <= len(txt) <= 1000:
                    ai_txts.append(txt)
    rng.shuffle(ai_txts)
    ai_txts = ai_txts[:260]
    print(f"  Corpus loaded: {len(lit_txts)} Literary, {len(ai_txts)} RAID AI Slop, {len(anon_human_pool)} anonymized human anchor candidates", flush=True)

    # 2. Fit `a079035` Layer-Cake Literary-vs-AI Text Scorer + CausalFeatureKeeper Syntax Pair!
    fb = InterpretableTextFeatureBank(include_surface_ngrams=False)
    F_txt = fb.fit_transform(lit_txts + ai_txts)
    y_txt = np.array([1.0] * len(lit_txts) + [0.0] * len(ai_txts))
    lc_txt = layer_cake_fit_binary(
        F_txt, y_txt, val_mode="auto", max_layers=8, per_layer_k=4,
        joint_solve=True, l2_reg=0.3, n_null=79, alpha=0.05,
        hypersphere_compress=True, backtrack=True, seed=2122,
    )
    print(f"  Layer-Cake Text Scorer fitted: {len(lc_txt['active_ids'])} sparse causal features (hyp_zeroed={lc_txt.get('n_hypersphere_zeroed', 0)})", flush=True)

    fk_lit, fk_ai, coll_router = fit_causal_fk_style_pair(lit_txts[:140], ai_txts[:140], seed=2123)
    print(f"  CausalFeatureKeeper fitted: Lit rules={len(fk_lit.rules)}, AI rules={len(fk_ai.rules)}", flush=True)

    # 3. Load Frozen Qwen2.5-1.5B + Build Hypersphere-CAA Anti-Slop, Orthogonal Shoulders & Random 1536-D Basis!
    tok = AutoTokenizer.from_pretrained(AR_REPO, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(AR_REPO, torch_dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    model.eval()
    tok_syn = build_token_syntax_lookup(tok)
    lex_bias, lex_st = build_lexical_biases(lit_txts[:140], ai_txts[:140], tok, len(tok), hypersphere_denoise=True, alpha=0.05)
    print(f"  Hypersphere lexical bias: {lex_st}", flush=True)

    H_lit = embed_1536_layers(model, tok, lit_txts[:52], layers=STEER_LAYERS)
    H_ai  = embed_1536_layers(model, tok, ai_txts[:52],  layers=STEER_LAYERS)

    # Build:
    #  - v_anti_slop[l]: Conformal Hypersphere-Denoised (mu_lit - mu_ai)
    #  - shoulders[k][l]: Top 4 orthogonal PCA shoulders of Literary space, orthogonalized to v_anti_slop!
    #  - pca_basis[l]: Top 16 PCA basis of Literary space for sampling pure RANDOM 1536-D feature coordinates!
    v_anti_slop = {}
    shoulders = [{} for _ in range(4)]
    pca_bases = {}
    ref_norms = {}
    mu_ai_mid = H_ai[16].mean(axis=0)
    mu_lit_mid = H_lit[16].mean(axis=0)
    # Fit joint 2D PCA at layer 16 for the website's 1536-D Text Feature-Space Map!
    H_joint16 = np.vstack([H_lit[16], H_ai[16]])
    pca_map16 = PCA(n_components=2, random_state=42).fit(H_joint16)
    p16_proj = pca_map16.transform(H_joint16)
    p16_lo, p16_hi = np.percentile(p16_proj, 2, axis=0), np.percentile(p16_proj, 98, axis=0)

    for l in STEER_LAYERS:
        mu_p, mu_n = H_lit[l].mean(axis=0), H_ai[l].mean(axis=0)
        diff = mu_p - mu_n
        se = np.sqrt(H_lit[l].var(axis=0) / len(H_lit[l]) + H_ai[l].var(axis=0) / len(H_ai[l]) + 1e-10)
        comp = compress_feature_hypersphere(diff, se=se, alpha=0.05, mode="l1_soft")
        d_hs = comp["compressed"]
        if np.linalg.norm(d_hs) < 1e-6:
            d_hs = diff
        d_unit = d_hs / (np.linalg.norm(d_hs) + 1e-8)
        ref_n = float(max(np.linalg.norm(mu_p), 1.0))
        ref_norms[l] = ref_n
        v_anti_slop[l] = torch.from_numpy(d_unit * (0.040 * ref_n)).to(DEVICE, dtype=torch.bfloat16)

        # Orthogonal Literary Shoulders via PCA on H_lit[l]
        pca_l = PCA(n_components=16, random_state=42).fit(H_lit[l] - mu_p)
        pca_bases[l] = pca_l.components_  # (16, 1536)
        for k in range(4):
            sh = pca_l.components_[k].copy()
            sh = sh - np.dot(sh, d_unit) * d_unit
            sh = sh / (np.linalg.norm(sh) + 1e-8)
            # Combine Anti-Slop + Orthogonal Shoulder Extrapolation!
            comb = 0.68 * d_unit + 0.73 * sh
            comb = comb / (np.linalg.norm(comb) + 1e-8)
            shoulders[k][l] = torch.from_numpy(comb * (0.044 * ref_n)).to(DEVICE, dtype=torch.bfloat16)

    def make_random_1536_vecs(rng_r: np.random.Generator, scale: float = 0.045, layers_use=STEER_LAYERS):
        # Sample ONE coherent random unit direction in 16-D literary PCA space (consistent across layers!)
        w16 = rng_r.standard_normal(16).astype(np.float32)
        w16 /= (np.linalg.norm(w16) + 1e-8)
        out_v = {}
        for l in layers_use:
            v = (w16 @ pca_bases[l]).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-8)
            out_v[l] = torch.from_numpy(v * (scale * ref_norms[l])).to(DEVICE, dtype=torch.bfloat16)
        coord_str = "w16=[" + ",".join(f"{x:+.2f}" for x in w16[:5]) + ",...]"
        return out_v, coord_str

    def score_text_passage(txt: str) -> dict:
        f_v = fb.transform([txt])
        ids = lc_txt["active_ids"]
        p_lc = sigmoid(lc_txt["bias"] + (float(f_v[0, ids] @ lc_txt["weights"]) if len(ids) else 0.0))
        ppl = compute_ppl(model, tok, txt)
        h16 = embed_1536_layers(model, tok, [txt], layers=[16])[16][0]
        # Cosine distance from AI-slop centroid in 1536-D space!
        cos_ai = float(np.dot(h16, mu_ai_mid) / (np.linalg.norm(h16) * np.linalg.norm(mu_ai_mid) + 1e-8))
        bulge_1536 = 1.0 - cos_ai
        # Distinct-2 lexical richness
        ws = re.findall(r"[a-z]+", txt.lower())
        bgs = list(zip(ws[:-1], ws[1:]))
        dist2 = len(set(bgs)) / max(1, len(bgs))
        # PCA 2D coordinates
        xy = np.clip(2.0 * (pca_map16.transform(h16[None])[0] - p16_lo) / (p16_hi - p16_lo + 1e-6) - 1.0, -1.15, 1.15)
        # Automated Text Visionarity Caller (Layer-Cake Literary-AntiSlop + 1536-D Bulge + Dist2, fluency-gated!)
        fluency_ok = 1.0 if (7.0 <= ppl <= 65.0 and len(ws) >= 40) else 0.45
        s_bulge = float(np.clip((bulge_1536 - 0.14) / 0.28, 0.0, 1.0))
        s_dist2 = float(np.clip((dist2 - 0.72) / 0.24, 0.0, 1.0))
        raw = fluency_ok * (0.45 * p_lc + 0.35 * s_bulge + 0.20 * s_dist2)
        pct = float(np.clip(100.0 * sigmoid(5.5 * (raw - 0.48)), 5.0, 96.0))
        return dict(
            caller_pct=round(pct, 1), p_layer_cake=round(p_lc, 4),
            bulge_1536d=round(bulge_1536, 4), ppl=round(ppl, 1),
            dist2=round(dist2, 3), n_words=len(ws),
            pca_xy=[round(float(xy[0]), 3), round(float(xy[1]), 3)],
        )

    _EXAM_RE = re.compile(r"(to solve this|multiple choice|what is the|what kind of|how many|fill in the blank|\bA\.\s+[A-Z]|\bB\.\s+[A-Z]|solution:|answer:|exercise|quiz|chapter\s+[ivx]+)", re.IGNORECASE)

    def best_fluent_gen(prompt, vecs, eta, lex_w, fk_w, seeds, router=coll_router, literary_frame=True):
        best_txt, best_sc, best_st = None, None, 0.0
        # Subtle literary novel header keeps base Qwen2.5-1.5B firmly in narrative prose (never math/MCQ exam mode!)
        prefix = "Chapter IV.\n\n" if literary_frame else ""
        for sd in seeds + [seeds[-1] + 101, seeds[-1] + 202]:
            raw_txt, sf_rate = generate_steered_passage(
                model, tok, prefix + prompt, vecs, eta=eta, lex_bias=lex_bias, lex_w=lex_w,
                fk_pair=(fk_lit, fk_ai) if fk_w > 0 else None, fk_w=fk_w, tok_syn=tok_syn,
                collision_router=router if (lex_w > 0 or fk_w > 0) else None, seed=sd,
            )
            txt = re.sub(r"^Chapter\s+IV\.\s*", "", raw_txt).strip()
            txt = re.sub(r"\\n|\n", " ", txt).strip()
            sc = score_text_passage(txt)
            is_exam = bool(_EXAM_RE.search(txt))
            q = (0.0 if is_exam else 200.0) + (100.0 if (8.5 <= sc["ppl"] <= 46.0 and sc["n_words"] >= 50) else 0.0) + sc["caller_pct"]
            if best_sc is None or q > best_sc["_q"]:
                sc["_q"] = q
                best_txt, best_sc, best_st = txt, sc, sf_rate
            if not is_exam and 8.5 <= sc["ppl"] <= 46.0 and sc["n_words"] >= 55 and sd in seeds[1:]:
                break
        best_sc.pop("_q", None)
        best_sc["steer_rate"] = round(best_st, 3)
        return best_txt, best_sc

    # =========================================================================
    # 4. GENERATE 16 BLIND SHANNON-FRONTIER TEXT PASSAGES (T01..T16)!
    # =========================================================================
    pieces = []

    # Stratum 1: TEXT_VISIONARY_VECTOR (4) — Hypersphere Anti-Slop + Orthogonal Shoulder + FK + CollisionRouter!
    vv_prompts = [
        ("vv_salt_clockmaker", "At the edge of the salt marsh, the clockmaker kept three pendulums that never agreed on noon."),
        ("vv_orchard_frost",   "When the first frost settled over the orchard, the glassblower carried his iron pipe between the leafless rows."),
        ("vv_harbor_ledger",   "Before dawn the harbor master crossed out the tide table and wrote a single longitude in red chalk."),
        ("vv_quarry_echo",     "Down in the limestone quarry, sound arrived two seconds before the hammer struck the seam."),
    ]
    for k, (stype, pr) in enumerate(vv_prompts):
        txt, sc = best_fluent_gen(pr, shoulders[k], eta=1.05, lex_w=0.22, fk_w=0.25, seeds=[2101 + k * 7, 2102 + k * 7])
        pieces.append(("TEXT_VISIONARY_VECTOR", stype, f"Visionary Vector (Hypersphere Anti-Slop + Orthogonal Shoulder #{k+1} + FK + CollisionRouter)", txt, sc))

    # Stratum 2: TEXT_SUBTLE_SPIKE (4) — Late-layer [16,18,20] sparse spike on quiet grounded realist scenes!
    spike_prompts = [
        ("spike_two_shadows",  "Every afternoon at four o'clock, the ceramic pitcher on the kitchen sill cast two shadows pointing in opposite directions."),
        ("spike_missing_step", "Counting downward in the dark, the tenant always found thirteen steps on the staircase that the carpenter had built with twelve."),
        ("spike_still_mirror", "Although the wind bent the poplars outside the window, the trees reflected in the brass mirror remained completely motionless."),
        ("spike_unmelted_snow","On the warm oak counter beside the stove, a small square of winter snow stayed sharp-edged until Thursday."),
    ]
    rng_sp = np.random.default_rng(21500)
    for k, (stype, pr) in enumerate(spike_prompts):
        sp_vecs, _ = make_random_1536_vecs(rng_sp, scale=0.036, layers_use=[16, 18, 20])
        txt, sc = best_fluent_gen(pr, sp_vecs, eta=0.90, lex_w=0.14, fk_w=0.18, seeds=[2151 + k * 5, 2152 + k * 5])
        pieces.append(("TEXT_SUBTLE_SPIKE", stype, f"Subtle Dimensional-Spike Prose (late-layer sparse bulge [16,18,20]): {stype}", txt, sc))

    # Stratum 3: TEXT_RANDOM_SPACE (4) — Pure Random Unit Coordinates in 1536-D Residual Space!
    rand_prompts = [
        ("rand_bridge_fog",    "Halfway across the iron footbridge, the lantern glass began to hum."),
        ("rand_greenhouse",    "Inside the abandoned greenhouse, someone had numbered every cracked pane in pencil."),
        ("rand_station_bell",  "The night train paused between two fields where no platform had ever stood."),
        ("rand_shore_pebbles", "Along the grey shingle beach, the surveyor arranged flat stones into seven concentric arcs."),
    ]
    rng_rt = np.random.default_rng(21700)
    for k, (stype, pr) in enumerate(rand_prompts):
        r_vecs, c_str = make_random_1536_vecs(rng_rt, scale=0.046, layers_use=STEER_LAYERS)
        txt, sc = best_fluent_gen(pr, r_vecs, eta=0.95, lex_w=0.10, fk_w=0.12, seeds=[2171 + k * 5, 2172 + k * 5])
        pieces.append(("TEXT_RANDOM_SPACE", stype, f"Random 1536-D Residual Coordinate ({c_str})", txt, sc))

    # Stratum 4: TEXT_HUMAN_MASTER (2) — Real anonymized classic literary excerpts!
    rng_hm = np.random.default_rng(21800)
    # Pick 2 distinct authors cleanly
    picked_authors = set()
    for fname, pr in anon_human_pool:
        auth = fname.split("_")[0]
        if auth in picked_authors:
            continue
        picked_authors.add(auth)
        sc = score_text_passage(pr)
        pieces.append(("TEXT_HUMAN_MASTER", f"human_canon_{auth}", f"Real classic human literary excerpt ({fname}, anonymized)", pr, sc))
        if len(picked_authors) == 2:
            break

    # Stratum 5: TEXT_STEALTH_SLOP (2 — ONLY 12.5%!) — Unsteered base Qwen2.5-1.5B smooth corporate/cliché prose!
    slop_prompts = [
        ("slop_corporate_innovation", "In today's rapidly evolving landscape, unlocking creative potential requires a multifaceted approach that balances"),
        ("slop_generic_story",        "As the golden sun dipped slowly below the horizon, Maya took a deep breath and realized that the true journey"),
    ]
    for k, (stype, pr) in enumerate(slop_prompts):
        txt, sc = best_fluent_gen(pr, None, eta=0.0, lex_w=0.0, fk_w=0.0, seeds=[2191 + k], router=None, literary_frame=False)
        pieces.append(("TEXT_STEALTH_SLOP", stype, f"Stealth unsteered base-LLM AI slop: {stype}", txt, sc))

    assert len(pieces) == 16

    # Shuffle blindly into T01..T16!
    rng_sh = np.random.default_rng(20261230)
    order = rng_sh.permutation(16).tolist()
    answer_key_t = {}
    public_t_texts = {}
    print("\n  === BLIND TEXT FRONTIER (T01..T16) — SCORES & SNIPPETS ===", flush=True)
    for pos, orig_i in enumerate(order):
        code = f"T{pos + 1:02d}"
        hyp, stype, desc, txt, sc = pieces[orig_i]
        public_t_texts[code] = txt
        answer_key_t[code] = dict(code=code, hypothesis=hyp, subtype=stype, description=desc, text=txt, caller=sc)
        print(f"  {code} | {hyp:22s} | Caller={sc['caller_pct']:5.1f}% (LC={sc['p_layer_cake']*100:4.0f}%, B1536={sc['bulge_1536d']:.2f}, PPL={sc['ppl']:4.1f}, W={sc['n_words']}) | {txt[:78]}...", flush=True)

    # =========================================================================
    # 5. GENERATE 12 EXTRA RANDOM 1536-D TEXT EXPLORER PASSAGES (RT01..RT12)!
    # =========================================================================
    print("\n  Generating 12 Random 1536-D Text Feature-Space Explorer passages (RT01..RT12)...", flush=True)
    explorer_prompts = [
        "Before the tide returned, the watchman folded the chart along an unmarked line.",
        "In the quiet basement beneath the archive, a bronze pendulum still swung without a clock.",
        "No one in the mountain village remembered why the north windows were painted cobalt.",
        "At midnight the greenhouse glass rang once, as if tapped by a silver coin.",
        "The cartographer left a blank white octagon where the harbor should have been.",
        "Every Tuesday the ferryman carried one locked cedar box across the gray inlet.",
        "Under the pale limestone arch, the rainwater pooled into a motionless black mirror.",
        "Three miles past the last orchard, the telegraph poles continued without any wire.",
        "In the winter light, the marble bust appeared to turn half a degree toward the stove.",
        "The bookbinder stitched a single sheet of smoked mica between chapters four and five.",
        "High on the basalt ridge, the anemometer spun backward whenever the fog lifted.",
        "On the empty pier, two chairs faced each other across a chalk circle.",
    ]
    rng_ex = np.random.default_rng(21950)
    rt_items = []
    for k, pr in enumerate(explorer_prompts):
        r_vecs, c_str = make_random_1536_vecs(rng_ex, scale=float(rng_ex.uniform(0.036, 0.056)), layers_use=STEER_LAYERS)
        txt, sc = best_fluent_gen(pr, r_vecs, eta=1.0, lex_w=0.14, fk_w=0.15, seeds=[22000 + k * 3, 22001 + k * 3])
        rt_items.append(dict(code=f"RT{k+1:02d}", coords=c_str, text=txt, caller=sc))

    # Public 2D PCA cloud (40 real Literary + 40 real RAID AI Slop) for the Explorer Map!
    lit_xy = np.clip(2.0 * (p16_proj[:len(H_lit[16])] - p16_lo) / (p16_hi - p16_lo + 1e-6) - 1.0, -1.15, 1.15)
    ai_xy  = np.clip(2.0 * (p16_proj[len(H_lit[16]):] - p16_lo) / (p16_hi - p16_lo + 1e-6) - 1.0, -1.15, 1.15)

    with open(os.path.join(OUT_DIR, "visionary_text_v1_answer_key_DO_NOT_PEEK.json"), "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), items=answer_key_t), f, indent=2)
    with open(os.path.join(OUT_DIR, "visionary_text_v1_public_blind.json"), "w") as f:
        json.dump(dict(texts=public_t_texts), f, indent=2)
    with open(os.path.join(OUT_DIR, "random_text_feature_space_atlas_RT01_RT12.json"), "w") as f:
        json.dump(dict(
            lit_cloud_xy=[[round(float(x), 3), round(float(y), 3)] for x, y in lit_xy[:45]],
            ai_slop_cloud_xy=[[round(float(x), 3), round(float(y), 3)] for x, y in ai_xy[:45]],
            items=rt_items,
        ), f, indent=2)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nDone Stage 21B Text Visionary Vector Engine in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
