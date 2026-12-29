"""Stage 6B: Comparative Mammalian Promoter Architecture of Ribosome Biogenesis (RiBi),
Ribosomal Proteins (RP), and PPRC1 across 7 Mammals Spanning 6 Orders of Magnitude in Mass
and 30x in Lifespan (Mouse, Little Brown Bat, Naked Mole-Rat, Human, Cow, Elephant, Blue Whale).

Fetches 100% REAL canonical TSS-anchored promoter sequences (-1000..+200 bp, strand-oriented 5'->3')
from the official Ensembl REST API (cached locally), and audits BOTH:
  1. Gene-Class Differences (RP vs. RiBi vs. PPRC1 vs. Matched Housekeeping Controls):
       - De novo Signed Autoseed (`autoseed_graph.kmer_nd`) positive peaks (+) & forbidden holes (-)
       - Core promoter grammar (TCT initiator at TSS -5..+10, TATA box -40..-18, GC & CpG O/E)
       - Growth/mitochondrial/ribosomal TF motifs (MYC E-box, NRF1, GABPA/ETS, YY1, SP/KLF,
         CREB/ATF, ZNF143/THAP11, E2F, NFY/CCAAT)
  2. Cross-Species Evolutionary Differences (Mouse vs. Bat, Naked Mole-Rat, Human, Cow, Elephant,
     Blue Whale) CONTROLLED against Matched Housekeeping Promoters (to separate genuine RP/RiBi/PPRC1
     regulatory evolution from genome-wide species GC/CpG drift!).
"""
import json
import math
import os
import re
import sys
import time
import urllib.request
import urllib.error
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
CACHE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data/ribosome_pprc1_promoters_cache.json"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage6b_ribosome_pprc1_promoters")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
from autoseed_graph import kmer_nd

SPECIES = [
    ("homo_sapiens",                 "Human",          62000.0,  122.5),
    ("mus_musculus",                 "Mouse",             20.5,    4.0),
    ("myotis_lucifugus",             "Bat",               10.0,   34.0),
    ("heterocephalus_glaber_female", "NakedMoleRat",      35.0,   37.0),
    ("bos_taurus",                   "Cow",           750000.0,   20.0),
    ("loxodonta_africana",           "Elephant",     4800000.0,   65.0),
    ("balaenoptera_musculus",        "BlueWhale",  136000000.0,  110.0),
]
SP_KEYS = [s[0] for s in SPECIES]
SP_SHORT = {s[0]: s[1] for s in SPECIES}
SP_MASS = {s[0]: s[2] for s in SPECIES}
SP_LIFE = {s[0]: s[3] for s in SPECIES}

GENE_SETS = {
    "PPRC1": ["PPRC1", "PPARGC1A", "PPARGC1B"],
    "RiBi": [
        "BOP1", "WDR12", "PES1", "NOP56", "NOP58", "FBL", "DKC1", "RRP9",
        "EBNA1BP2", "RRS1", "BYSL", "URB1", "DDX21", "NOLC1", "GAR1", "NHP2", "GNL3", "NPM1",
    ],
    "RP": [
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL11", "RPL13", "RPL19",
        "RPS2", "RPS3", "RPS6", "RPS7", "RPS8", "RPS11", "RPS14", "RPS15", "RPS19",
    ],
    "Control": [
        "GAPDH", "ACTB", "TBP", "HPRT1", "SDHA", "POLR2A", "TUBA1B", "PGK1", "B2M", "PPIA", "YWHAZ", "HMBS",
    ],
}

# Canonical growth / ribosomal / mitochondrial TF regexes (plus reverse complement!)
MOTIF_PATTERNS = {
    "MYC_Ebox":   ("CACGTG",),                           # Classic Myc/MAX canonical E-box
    "MYC_noncan": ("CATGTG", "CACATG"),                  # Non-canonical E-box
    "GABPA_ETS":  ("CCGGAAG", "CTTCCGG", "GGAAGT", "ACTTCC"),  # ETS / GABPA
    "YY1":        ("GCCAT", "ATGGC", "CCATATT", "AATATGG"),     # YY1 core (downstream/proximal RP!)
    "NRF1":       ("GCGCATGCGC", "TGCGCATGCG", "CGCATGCGCA", "GCGCACGCGC", "TGCGCACGCG", "CGCGTGCGCA"),  # NRF1 palindrome
    "NRF1_half":  ("GCGCAT", "ATGCGC", "GCGCAC", "GTGCGC"),     # NRF1 high-affinity half-core
    "SP_KLF":     ("GGGCGG", "CCGCCC", "GGGCGGG", "CCCGCCC"),   # SP1/KLF GC-box
    "CREB_ATF":   ("TGACGTCA", "TGACGT", "ACGTCA"),             # CREB/ATF (key PPRC1 regulator!)
    "ZNF143_SBS": ("ACTACA", "TGTAGT", "TCCCAG", "CTGGGA"),     # ZNF143/THAP11/Ronin (RiBi!)
    "E2F":        ("TTTCGCGC", "GCGCGAAA", "TTTGGCGC", "GCGCCAAA", "TTCGCG", "CGCGAA"),
    "NFY_CCAAT":  ("CCAAT", "ATTGG"),
    "TATA":       ("TATAAA", "TATAWA"),
}


def _http_json(url, data=None, retries=3):
    for attempt in range(retries):
        try:
            headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "SAN-Visionary/1.0"}
            body = json.dumps(data).encode("utf-8") if data is not None else None
            req = urllib.request.Request(url, data=body, headers=headers, method=("POST" if body else "GET"))
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(float(e.headers.get("Retry-After", 1.5)))
            elif e.code in (400, 404):
                return None
            else:
                time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def fetch_or_load_promoters():
    if os.path.exists(CACHE_PATH):
        print(f"Loading cached real Ensembl promoters -> {CACHE_PATH}", flush=True)
        return json.load(open(CACHE_PATH))

    print("Fetching real mammalian TSS promoters (-1000..+200 bp) from Ensembl REST API...", flush=True)
    all_symbols = [g for gs in GENE_SETS.values() for g in gs]

    # 1. Batch lookup all human gene IDs
    hu_info = _http_json("https://rest.ensembl.org/lookup/symbol/homo_sapiens", data={"symbols": all_symbols}) or {}
    orth_ids = {}  # (symbol, sp) -> ensembl_gene_id
    for sym in all_symbols:
        if sym in hu_info and isinstance(hu_info[sym], dict) and "id" in hu_info[sym]:
            gid = hu_info[sym]["id"]
            orth_ids[(sym, "homo_sapiens")] = gid
            hom = _http_json(f"https://rest.ensembl.org/homology/id/human/{gid}?type=orthologues;sequence=none")
            if hom and hom.get("data"):
                # Prefer 1-to-1 orthologs first
                by_sp = {}
                for h in hom["data"][0].get("homologies", []):
                    sp = h["target"]["species"]
                    if sp in SP_SHORT:
                        is_1to1 = (h.get("type") == "ortholog_one2one")
                        if sp not in by_sp or (is_1to1 and not by_sp[sp][1]):
                            by_sp[sp] = (h["target"]["id"], is_1to1)
                for sp, (tid, _) in by_sp.items():
                    orth_ids[(sym, sp)] = tid
            time.sleep(0.08)

    print(f"  Mapped {len(orth_ids)} (gene, species) ortholog IDs across {len(all_symbols)} genes x {len(SPECIES)} species", flush=True)

    # 2. Batch lookup canonical transcript TSS coordinates for all gene IDs (chunked by 100)
    all_ids = sorted(set(orth_ids.values()))
    id_meta = {}
    for i0 in range(0, len(all_ids), 80):
        chunk = all_ids[i0:i0 + 80]
        res = _http_json("https://rest.ensembl.org/lookup/id?expand=1", data={"ids": chunk}) or {}
        for gid, info in res.items():
            if not isinstance(info, dict):
                continue
            # Pick canonical transcript TSS if available, else gene 5' end
            tss = info["start"] if info["strand"] == 1 else info["end"]
            for tr in info.get("Transcript", []):
                if tr.get("is_canonical") == 1:
                    tss = tr["start"] if tr["strand"] == 1 else tr["end"]
                    break
            id_meta[gid] = dict(
                species=info["species"],
                region=info["seq_region_name"],
                strand=int(info["strand"]),
                tss=int(tss),
            )
        time.sleep(0.15)

    # 3. Fetch strand-oriented TSS -1000..+200 bp promoter sequences in species batches!
    by_sp_regions = defaultdict(list)
    for (sym, sp), gid in orth_ids.items():
        m = id_meta.get(gid)
        if not m:
            continue
        tss, st = m["tss"], m["strand"]
        if st == 1:
            s0, s1 = max(1, tss - 1000), tss + 200
        else:
            s0, s1 = max(1, tss - 200), tss + 1000
        reg_str = f"{m['region']}:{s0}..{s1}:{st}"
        by_sp_regions[sp].append((sym, gid, reg_str))

    promoters = {}  # sym -> sp -> {seq, gid, region}
    for sp, items in by_sp_regions.items():
        print(f"  Fetching {len(items)} promoters for {SP_SHORT[sp]} ({sp})...", flush=True)
        for i0 in range(0, len(items), 35):
            chunk = items[i0:i0 + 35]
            regs = [x[2] for x in chunk]
            seqs = _http_json(f"https://rest.ensembl.org/sequence/region/{sp}", data={"regions": regs})
            if isinstance(seqs, list) and len(seqs) == len(chunk):
                for (sym, gid, reg_str), sq_obj in zip(chunk, seqs):
                    seq = sq_obj.get("seq", "").upper()
                    if len(seq) >= 1100 and seq.count("N") < 80:
                        promoters.setdefault(sym, {})[sp] = dict(seq=seq, gid=gid, region=reg_str)
            else:
                # Fallback individual fetch if one contig had out-of-bounds coord
                for sym, gid, reg_str in chunk:
                    sq_obj = _http_json(f"https://rest.ensembl.org/sequence/region/{sp}/{reg_str}")
                    if isinstance(sq_obj, dict):
                        seq = sq_obj.get("seq", "").upper()
                        if len(seq) >= 1100 and seq.count("N") < 80:
                            promoters.setdefault(sym, {})[sp] = dict(seq=seq, gid=gid, region=reg_str)
            time.sleep(0.15)

    with open(CACHE_PATH, "w") as f:
        json.dump(promoters, f)
    print(f"  Cached {sum(len(v) for v in promoters.values())} real promoters -> {CACHE_PATH}", flush=True)
    return promoters


def seq_features(seq: str) -> dict:
    """Compute exact promoter architecture features on 1201-bp TSS-anchored sequence (-1000..+200, TSS at index 1000)."""
    # Proximal core window: -300..+100 (indices 700..1100) and core TSS window (-40..+20: 960..1020)
    prox = seq[700:1100]
    core_tss = seq[990:1012]    # -10..+12 for TCT polypyrimidine initiator!
    tata_win = seq[958:986]     # -42..-14 for TATA box!
    L = max(len(prox) - prox.count("N"), 1)
    gc = (prox.count("G") + prox.count("C")) / L
    c_f = prox.count("C") / L
    g_f = prox.count("G") / L
    cpg_oe = (prox.count("CG") / max(L - 1, 1)) / max(c_f * g_f, 1e-6)

    # TCT initiator motif: YYC+1TTTYY (at least 5/6 pyrimidines containing C+T around TSS)
    tct_hit = int(bool(re.search(r"[CT]{2}CTTT[CT]{2}", core_tss)))
    tata_hit = int(bool(re.search(r"TATA[AT]A", tata_win)))
    # Downstream YY1 (+1..+60, classic RP promoter hallmark!)
    yy1_down = int(bool(re.search(r"GCCAT|ATGGC|CCAT[AT]TT|AA[AT]ATGG", seq[1000:1080])))

    out = dict(gc_prox=gc, cpg_oe=cpg_oe, tct_tss=tct_hit, tata_core=tata_hit, yy1_downstream=yy1_down)
    for mname, pats in MOTIF_PATTERNS.items():
        if mname == "TATA":
            continue
        cnt = 0
        for p in pats:
            # Non-overlapping count across proximal promoter (-500..+150: indices 500..1150)
            cnt += len(re.findall(f"(?={p})", seq[500:1150]))
        # Halve symmetric double-counted hits when both fwd & rc are in pats (keep raw site count)
        out[mname] = cnt
    return out


def de_novo_signed_autoseed_compare(seqs_a: list[str], seqs_b: list[str], k: int = 6):
    """Run real `autoseed_graph.kmer_nd` signed contrastive discovery (both strands!) on
    proximal promoters (-400..+120) to blindly find enriched peaks (+) and depleted holes (-)."""
    dm = {"A": 0, "C": 1, "G": 2, "T": 3}
    def _conv(sl):
        out = []
        for s in sl:
            w = s[600:1120]
            a = np.array([dm[c] for c in w if c in dm], dtype=np.uint8)
            if len(a) >= k:
                out.append(a); out.append((3 - a[::-1]).astype(np.uint8))
        return out
    ca = kmer_nd.count_patches(_conv(seqs_a), shape=(k,))
    cb = kmer_nd.count_patches(_conv(seqs_b), shape=(k,))
    na = max(len(seqs_a), 1); nb = max(len(seqs_b), 1)
    p_share = na / float(na + nb)
    pos_sc, neg_sc = {}, {}
    for key in set(ca) | set(cb):
        a, b = ca.get(key, 0), cb.get(key, 0)
        tot = a + b
        if tot < 12:
            continue
        exp_a = tot * p_share
        z = (a - exp_a) / math.sqrt(max(exp_a * (1.0 - p_share), 1.0))
        if z >= 3.0 and a >= 8:
            pos_sc[key] = float(z)
        elif z <= -3.0 and b >= 8:
            neg_sc[key] = float(-z)
    # Deduplicate reverse complements in reported top maxima
    def _dedup(sc_d):
        if not sc_d: return []
        res, seen = [], set()
        for p, val in kmer_nd.local_maxima(sc_d, shape=(k,), min_score=3.0):
            s = "".join("ACGT"[int(x)] for x in p)
            rc = "".join("TGCA"["ACGT".index(c)] for c in s[::-1])
            if s not in seen and rc not in seen:
                seen.add(s); seen.add(rc)
                res.append((s, round(val, 2)))
            if len(res) >= 8:
                break
        return res
    return _dedup(pos_sc), _dedup(neg_sc)


def main():
    t0 = time.time()
    promoters = fetch_or_load_promoters()

    # 1. Compute features for every (gene_class, gene, species)
    class_feats = defaultdict(list)
    by_class_sp = defaultdict(lambda: defaultdict(list))
    pprc1_table = {}

    for cls, genes in GENE_SETS.items():
        for g in genes:
            sp_map = promoters.get(g, {})
            for sp, info in sp_map.items():
                f = seq_features(info["seq"])
                f["gene"] = g; f["species"] = sp; f["class"] = cls
                class_feats[cls].append(f)
                by_class_sp[cls][sp].append(f)
                if g == "PPRC1":
                    pprc1_table[SP_SHORT[sp]] = f

    # 2. Gene-Class Comparison Summary (across all 7 mammals pooled AND human/mouse separately!)
    feat_keys = ["gc_prox", "cpg_oe", "tct_tss", "tata_core", "yy1_downstream",
                 "MYC_Ebox", "NRF1", "NRF1_half", "GABPA_ETS", "YY1", "SP_KLF", "CREB_ATF", "ZNF143_SBS", "E2F", "NFY_CCAAT"]

    cls_summary = {}
    for cls in ("RP", "RiBi", "PPRC1", "Control"):
        rows = class_feats[cls]
        cls_summary[cls] = dict(
            n_promoters=len(rows),
            means={k: round(float(np.mean([r[k] for r in rows])), 3) for k in feat_keys},
        )

    # Statistical tests: RP vs RiBi, RP vs Control, RiBi vs Control
    pvals_rp_vs_ribi = {}
    for k in feat_keys:
        a = [r[k] for r in class_feats["RP"]]
        b = [r[k] for r in class_feats["RiBi"]]
        if a and b:
            u = mannwhitneyu(a, b, alternative="two-sided")
            pvals_rp_vs_ribi[k] = round(float(u.pvalue), 6)

    # De novo Signed Autoseed: RP vs Control, RiBi vs Control, RP vs RiBi!
    rp_seqs   = [promoters[g][sp]["seq"] for g in GENE_SETS["RP"] for sp in promoters.get(g, {})]
    ribi_seqs = [promoters[g][sp]["seq"] for g in GENE_SETS["RiBi"] for sp in promoters.get(g, {})]
    ctrl_seqs = [promoters[g][sp]["seq"] for g in GENE_SETS["Control"] for sp in promoters.get(g, {})]

    as_rp_vs_ctrl_pos, as_rp_vs_ctrl_neg     = de_novo_signed_autoseed_compare(rp_seqs, ctrl_seqs)
    as_ribi_vs_ctrl_pos, as_ribi_vs_ctrl_neg = de_novo_signed_autoseed_compare(ribi_seqs, ctrl_seqs)
    as_rp_vs_ribi_pos, as_rp_vs_ribi_neg     = de_novo_signed_autoseed_compare(rp_seqs, ribi_seqs)

    # 3. Cross-Species Comparison (Mouse vs Bat vs NakedMoleRat vs Human vs Cow vs Elephant vs BlueWhale)
    # Controlled against matched Control promoters! (Delta = Class_sp - Control_sp!)
    sp_trends = {}
    for cls in ("RP", "RiBi", "Control"):
        sp_trends[cls] = {}
        for sp in SP_KEYS:
            rows = by_class_sp[cls][sp]
            if rows:
                sp_trends[cls][SP_SHORT[sp]] = dict(
                    n=len(rows),
                    **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("gc_prox", "cpg_oe", "tct_tss", "yy1_downstream", "MYC_Ebox", "NRF1_half", "GABPA_ETS", "SP_KLF", "CREB_ATF", "ZNF143_SBS")}
                )

    # Correlate species-level excess (Class - Control) with log10(BodyMass) and log10(Lifespan) across the 7 mammals!
    sp_corr_mass_life = {}
    for cls in ("RP", "RiBi"):
        sp_corr_mass_life[cls] = {}
        for fk in ("gc_prox", "cpg_oe", "tct_tss", "yy1_downstream", "MYC_Ebox", "NRF1_half", "GABPA_ETS", "SP_KLF", "CREB_ATF", "ZNF143_SBS"):
            xs_m, xs_l, ys_raw, ys_ctrl_adj = [], [], [], []
            for sp, sname, mg, ly in SPECIES:
                if sname in sp_trends[cls] and sname in sp_trends["Control"]:
                    xs_m.append(math.log10(mg)); xs_l.append(math.log10(ly))
                    ys_raw.append(sp_trends[cls][sname][fk])
                    ys_ctrl_adj.append(sp_trends[cls][sname][fk] - sp_trends["Control"][sname][fk])
            if len(xs_m) >= 5 and np.std(ys_ctrl_adj) > 1e-6:
                rm = spearmanr(xs_m, ys_ctrl_adj)
                rl = spearmanr(xs_l, ys_ctrl_adj)
                sp_corr_mass_life[cls][fk] = dict(
                    rho_mass_ctrl_adj=round(float(rm.statistic), 3),
                    p_mass=round(float(rm.pvalue), 4),
                    rho_life_ctrl_adj=round(float(rl.statistic), 3),
                    p_life=round(float(rl.pvalue), 4),
                )

    # Plot 3-Panel Summary Figure
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=160)
    fig.suptitle("Comparative Mammalian Promoter Architecture: Ribosomal Proteins (RP), Ribosome Biogenesis (RiBi) & PPRC1 (7 Mammals)", fontsize=12.5, fontweight="bold", y=0.98)

    # Panel A: Gene-Class Signature Comparison (RP vs RiBi vs PPRC1 vs Control)
    ax = axes[0]
    plot_ks = ["tct_tss", "yy1_downstream", "MYC_Ebox", "NRF1_half", "GABPA_ETS", "SP_KLF", "CREB_ATF", "ZNF143_SBS"]
    plot_lbls = ["TCT\n(TSS)", "YY1\n(+1..+80)", "MYC\nCACGTG", "NRF1\nCore", "GABPA\nETS", "SP/KLF\nGGGCGG", "CREB\nTGACGT", "ZNF143\nSBS"]
    x = np.arange(len(plot_ks)); w = 0.20
    # Normalize each feature by max across classes for clean comparative heatmap/bar profile, annotate raw means!
    for j, (cls, col) in enumerate([("RP", "#2563eb"), ("RiBi", "#059669"), ("PPRC1", "#dc2626"), ("Control", "#64748b")]):
        vals = [cls_summary[cls]["means"][k] for k in plot_ks]
        norm_v = [vals[i] / max(max(cls_summary[c]["means"][plot_ks[i]] for c in ("RP", "RiBi", "PPRC1", "Control")), 1e-6) for i in range(len(plot_ks))]
        ax.bar(x + (j - 1.5) * w, norm_v, width=w, color=col, label=f"{cls} (n={cls_summary[cls]['n_promoters']})")
    ax.set_xticks(x); ax.set_xticklabels(plot_lbls, fontsize=7.6)
    ax.set_ylabel("Relative Promoter Motif Enrichment (scaled to max=1.0)", fontweight="bold")
    ax.set_title("A. Promoter Motif Grammar: RP vs RiBi vs PPRC1 vs Control", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-Species Divergence (Mouse -> Bat -> MoleRat -> Human -> Cow -> Elephant -> BlueWhale)
    ax = axes[1]
    sp_order = ["Mouse", "Bat", "NakedMoleRat", "Human", "Cow", "Elephant", "BlueWhale"]
    sx = np.arange(len(sp_order))
    for cls, col, mk in [("RP", "#2563eb", "o-"), ("RiBi", "#059669", "s-"), ("Control", "#64748b", "^--")]:
        cpgs = [sp_trends[cls].get(s, {}).get("cpg_oe", np.nan) for s in sp_order]
        ax.plot(sx, cpgs, mk, color=col, lw=2.2, markersize=6, label=f"{cls} CpG O/E")
    ax.set_xticks(sx); ax.set_xticklabels(sp_order, rotation=22, fontsize=8.0)
    ax.set_ylabel("Proximal Promoter CpG Observed/Expected", fontweight="bold")
    ax.set_title("B. Cross-Species Promoter CpG O/E (RP vs RiBi vs Control)", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=8.0); ax.grid(alpha=0.25)

    # Panel C: PPRC1 Promoter Architecture Across the 7 Mammals!
    ax = axes[2]
    p_sp = [s for s in sp_order if s in pprc1_table]
    p_feats = ["MYC_Ebox", "NRF1_half", "GABPA_ETS", "SP_KLF", "CREB_ATF", "ZNF143_SBS"]
    mat = np.array([[pprc1_table[s][f] for f in p_feats] for s in p_sp], dtype=np.float64)
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(p_sp))); ax.set_yticklabels(p_sp, fontsize=8.3)
    ax.set_xticks(np.arange(len(p_feats))); ax.set_xticklabels(["MYC", "NRF1", "ETS", "SP1", "CREB", "ZNF143"], fontsize=8.0)
    for i in range(len(p_sp)):
        for j in range(len(p_feats)):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if mat[i, j] > mat.max() * 0.55 else "black")
    ax.set_title("C. PPRC1 Promoter (-500..+150) Motif Counts Across 7 Mammals", fontweight="bold", fontsize=9.8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = os.path.join(OUT_DIR, "stage6b_ribosome_pprc1_promoters.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    out = dict(
        runtime_sec=round(time.time() - t0, 2),
        class_summary=cls_summary,
        pvals_rp_vs_ribi=pvals_rp_vs_ribi,
        autoseed_rp_vs_ctrl=dict(peaks=as_rp_vs_ctrl_pos, holes=as_rp_vs_ctrl_neg),
        autoseed_ribi_vs_ctrl=dict(peaks=as_ribi_vs_ctrl_pos, holes=as_ribi_vs_ctrl_neg),
        autoseed_rp_vs_ribi=dict(peaks=as_rp_vs_ribi_pos, holes=as_rp_vs_ribi_neg),
        species_trends=sp_trends,
        species_ctrl_adjusted_corrs=sp_corr_mass_life,
        pprc1_by_species=pprc1_table,
    )
    out_json = os.path.join(OUT_DIR, "stage6b_ribosome_pprc1_promoters.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== STAGE 6B COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)
    print("\n[1. Gene-Class Promoter Means across 7 Mammals]")
    for cls in ("RP", "RiBi", "PPRC1", "Control"):
        m = cls_summary[cls]["means"]
        print(f"  {cls:8s} (n={cls_summary[cls]['n_promoters']:3d}) | GC={m['gc_prox']:.3f} CpG={m['cpg_oe']:.2f} | TCT={m['tct_tss']:.2f} TATA={m['tata_core']:.2f} YY1dn={m['yy1_downstream']:.2f} | MYC={m['MYC_Ebox']:.2f} NRF1h={m['NRF1_half']:.2f} ETS={m['GABPA_ETS']:.2f} SP={m['SP_KLF']:.2f} CREB={m['CREB_ATF']:.2f} ZNF143={m['ZNF143_SBS']:.2f}")
    print("\n[2. De Novo Signed Autoseed (k=6, zero motif priors!)]")
    print("  RP   vs Ctrl Peaks (+):", as_rp_vs_ctrl_pos[:5], "| Holes (-):", as_rp_vs_ctrl_neg[:4])
    print("  RiBi vs Ctrl Peaks (+):", as_ribi_vs_ctrl_pos[:5], "| Holes (-):", as_ribi_vs_ctrl_neg[:4])
    print("  RP   vs RiBi Peaks (+):", as_rp_vs_ribi_pos[:5], "| Holes (RiBi>RP):", as_rp_vs_ribi_neg[:5])
    print("\n[3. PPRC1 Promoter Across All 7 Mammals]")
    for s in sp_order:
        if s in pprc1_table:
            p = pprc1_table[s]
            print(f"  {s:13s} | GC={p['gc_prox']:.2f} CpG={p['cpg_oe']:.2f} | MYC={p['MYC_Ebox']} NRF1={p['NRF1']}/{p['NRF1_half']} ETS={p['GABPA_ETS']} SP={p['SP_KLF']} CREB={p['CREB_ATF']} ZNF143={p['ZNF143_SBS']} YY1={p['YY1']}")
    print("\n[4. Control-Adjusted Cross-Species Correlations w/ Body Mass & Lifespan]")
    for cls, d in sp_corr_mass_life.items():
        sig = {k: v for k, v in d.items() if abs(v["rho_mass_ctrl_adj"]) >= 0.65 or abs(v["rho_life_ctrl_adj"]) >= 0.65}
        print(f"  {cls}: {sig}")


if __name__ == "__main__":
    main()
