"""Stage 6C: Full `motifscan` (tss_motif v1.11.0) PWM, Positional TSS, and De Novo Autoseed
Comparative Analysis of Ribosomal Protein (RP), Ribosome Biogenesis (RiBi), and PPRC1 Promoters
Across 7 Mammals (Human, Mouse, Little Brown Bat, Naked Mole-Rat, Cow, Elephant, Blue Whale).

Uses the cached Ensembl TSS-anchored promoters (-1000..+200 bp, strand-oriented 5'->3', TSS=1000)
and runs ALL FOUR `motifscan` (`tss_motif`) engines:
  1. `tm.known_motifs` across ALL 1,987 HT-SELEX / CAP-SELEX / Methyl-HT-SELEX / JASPAR PWMs
     on proximal promoters (-350..+100 bp) for:
       - RP vs Control, RiBi vs Control, RP vs RiBi, PPRC1 vs Control, PPRC1 vs RiBi, PPRC1 vs RP,
         and PPRC1 vs PPARGC1A/PPARGC1B!
  2. `tm.autoseed` de novo motif discovery (`background="markov_ladder"`, microsatellite masking)
     on RP vs Control, RiBi vs Control, and RP vs RiBi (both vs Control and vs markov_ladder).
  3. `tm.scan_tss` exact base-pair positional profiles (-250..+150 bp around TSS) for the top
     enriched TF families across RP, RiBi, PPRC1, and Control.
  4. Per-promoter, per-species `tm.scan_genome` quantification across all 7 mammals (controlled
     against matched Housekeeping Controls) + complete per-species dissection of the `PPRC1` promoter!
"""
import json
import math
import os
import sys
import tempfile
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/motifscan")
import tss_motif as tm

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
CACHE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data/ribosome_pprc1_promoters_cache.json"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage6c_motifscan_promoters")
os.makedirs(OUT_DIR, exist_ok=True)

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
    "PPRC1_only": ["PPRC1"],
    "PGC1_AB": ["PPARGC1A", "PPARGC1B"],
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


def write_fa(records, path):
    with open(path, "w") as f:
        for name, seq in records:
            f.write(f">{name}\n{seq}\n")


def tf_family(motif_name: str) -> str:
    """Extract clean TF symbol prefix from motifscan's motif naming convention."""
    s = motif_name
    if s.startswith("MA") and "_" in s:
        s = s.split("_", 1)[1]
    parts = s.split("_")
    return parts[0].upper()


def top_unique_families(table, n=15, positive=True):
    """Return top-n distinct TF families from a `known_motifs` table."""
    rows = table if positive else table[::-1]
    seen = set()
    out = []
    for r in rows:
        fam = tf_family(str(r["name"]))
        if fam in seen:
            continue
        seen.add(fam)
        out.append(dict(
            motif=str(r["name"]),
            tf=fam,
            width=int(r["width"]),
            sig=int(r["signal"]),
            bg=int(r["background"]),
            sig_per_kb=round(float(r["signal_per_kb"]), 3),
            bg_per_kb=round(float(r["background_per_kb"]), 3),
            fold=round(float(r["fold"]), 3),
            z=round(float(r["z"]), 3),
        ))
        if len(out) >= n:
            break
    return out


def pick_representative_motifs(all_names):
    """Exact canonical HT-SELEX/JASPAR/Sahu2022 monomeric/dimeric PWMs for key promoter TFs."""
    exact_map = {
        "BANP_jasp": "MA2503.1_Banp",
        "BANP_Sahu": "BANP_Sahu2022",
        "ZNF143":    "MA0088.3_ZNF143",
        "THAP11":    "MA1573.2_Thap11",
        "MYC":       "MA0147.4_MYC",
        "USF1":      "USF1_dimeric_HT-SELEX_ID-3120",
        "GABPA_ETS": "GABPA_monomeric_HT-SELEX_ID-0116",
        "YY1":       "YY1_monomeric_HT-SELEX_ID-3884",
        "NRF1":      "NRF1_dimeric_HT-SELEX_ID-0194",
        "CREB1":     "CREB1_dimeric_HT-SELEX_ID-3183",
        "ATF4":      "ATF4_dimeric_HT-SELEX_ID-3258",
        "SP1":       "MA0079.5_SP1",
        "SP2":       "SP2_monomeric_HT-SELEX_ID-3791",
        "NFYA":      "MA0060.4_NFYA",
        "E2F1":      "E2F1_dimeric_HT-SELEX_ID-0750",
        "TBP_TATA":  "MA0108.3_TBP",
        "TP53":      "MA0106.3_TP53",
    }
    name_set = set(all_names)
    return {k: v for k, v in exact_map.items() if v in name_set}


def main():
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"Promoter cache not ready yet: {CACHE_PATH}")
    promoters = json.load(open(CACHE_PATH))
    print(f"Loaded cached promoters: {len(promoters)} genes, {sum(len(v) for v in promoters.values())} sequences", flush=True)

    all_mnames = tm.motif_names()
    print(f"motifscan (tss_motif {tm.__version__}) database: {len(all_mnames)} experimental PWMs", flush=True)

    tmp = tempfile.mkdtemp(prefix="stage6c_motifscan_")

    # Organize full (-1000..+200, TSS=1000) and proximal (-350..+100, indices 650..1100) sequences
    full_by_cls = defaultdict(list)
    prox_by_cls = defaultdict(list)
    all_prox_records = []
    rec_meta = {}

    for cls, genes in GENE_SETS.items():
        for g in genes:
            for sp in SP_KEYS:
                rec = promoters.get(g, {}).get(sp)
                if not rec:
                    continue
                seq = rec["seq"]
                if len(seq) < 1120:
                    continue
                # Slice -500..+200 (701 bp <= MAX_READ_LEN=1000, TSS at index 500) for scan_tss!
                rid = f"{cls}__{g}__{SP_SHORT[sp]}__pos_500"
                full_by_cls[cls].append((rid, seq[500:1201]))
                prox_id = f"{cls}__{g}__{SP_SHORT[sp]}"
                prox_seq = seq[650:1100]  # -350..+100 around TSS
                prox_by_cls[cls].append((prox_id, prox_seq))
                all_prox_records.append((prox_id, prox_seq))
                rec_meta[prox_id] = dict(cls=cls, gene=g, sp=sp, sp_short=SP_SHORT[sp])

    # Write FASTAs
    fa_prox = {}
    fa_full = {}
    for cls in GENE_SETS:
        p_prox = os.path.join(tmp, f"{cls}_prox.fa")
        p_full = os.path.join(tmp, f"{cls}_full.fa")
        write_fa(prox_by_cls[cls], p_prox)
        write_fa(full_by_cls[cls], p_full)
        fa_prox[cls] = p_prox
        fa_full[cls] = p_full
        print(f"  {cls:10s}: {len(prox_by_cls[cls]):3d} mammalian promoters", flush=True)

    fa_all_prox = os.path.join(tmp, "all_prox.fa")
    write_fa(all_prox_records, fa_all_prox)

    # =========================================================================
    # 1. FULL 1,987-PWM `known_motifs` ENRICHMENT ACROSS GENE CLASSES (-350..+100)
    # =========================================================================
    print("\n[1/4] Scanning ALL 1,987 HT-SELEX/CAP-SELEX/JASPAR PWMs via tss_motif.known_motifs...", flush=True)
    contrasts = [
        ("RP_vs_Control",     "RP",         "Control"),
        ("RiBi_vs_Control",   "RiBi",       "Control"),
        ("RP_vs_RiBi",        "RP",         "RiBi"),
        ("PPRC1_vs_Control",  "PPRC1_only", "Control"),
        ("PPRC1_vs_RiBi",     "PPRC1_only", "RiBi"),
        ("PPRC1_vs_RP",       "PPRC1_only", "RP"),
        ("PPRC1_vs_PGC1AB",   "PPRC1_only", "PGC1_AB"),
        ("PGC1AB_vs_Control", "PGC1_AB",    "Control"),
    ]
    known_results = {}
    for cname, c_sig, c_bg in contrasts:
        res = tm.known_motifs(fa_prox[c_sig], fa_prox[c_bg], frac=0.85, threads=4)
        tbl = res["table"]
        top_pos = top_unique_families(tbl, n=12, positive=True)
        top_neg = top_unique_families(tbl, n=8, positive=False)
        known_results[cname] = dict(enriched=top_pos, depleted=top_neg)
        p_str = ", ".join(f"{x['tf']}(z={x['z']:+.1f}, {x['fold']:.2f}x)" for x in top_pos[:6])
        n_str = ", ".join(f"{x['tf']}(z={x['z']:+.1f}, {x['fold']:.2f}x)" for x in top_neg[:4])
        print(f"  {cname:18s} | +: {p_str}", flush=True)
        print(f"  {'':18s} | -: {n_str}", flush=True)

    # =========================================================================
    # 2. DE NOVO `tss_motif.autoseed` DISCOVERY (ZERO DATABASE ASSUMPTIONS!)
    # =========================================================================
    print("\n[2/4] Running de novo `tss_motif.autoseed` (markov_ladder + contrastive)...", flush=True)
    autoseed_summary = {}
    for label, sig_cls, bg_spec in [
        ("RP_vs_Control",      "RP",      fa_prox["Control"]),
        ("RiBi_vs_Control",    "RiBi",    fa_prox["Control"]),
        ("RP_vs_RiBi",         "RP",      fa_prox["RiBi"]),
        ("RiBi_vs_RP",         "RiBi",    fa_prox["RP"]),
        ("RP_vs_MarkovLadder", "RP",      "markov_ladder"),
        ("RiBi_vs_MarkovLadder", "RiBi",  "markov_ladder"),
    ]:
        try:
            a = tm.autoseed(
                fa_prox[sig_cls], bg_spec,
                z=3.0, motif_z=3.0, count_threshold=6, svg=False, threads=4,
                suppress_microsatellites=(1, 2, 3, 4),
            )
            ms = []
            for m in a.get("motifs", [])[:10]:
                # Extract consensus directly from PWM counts if string key isn't named "consensus"
                seed = str(m.get("final_seed") or m.get("seed") or m.get("initial_seed") or "")
                cons = str(m.get("consensus") or "")
                if not cons and "counts" in m:
                    arr = np.asarray(m["counts"], float)
                    if arr.ndim == 2 and arr.shape[0] == 4:
                        cons = "".join("ACGT"[int(i)] for i in np.argmax(arr, axis=0))
                z = float(m.get("motif_z") or m.get("z") or m.get("seed_z") or m.get("enrichment_z") or 0.0)
                fold = float(m.get("fold") or m.get("enrichment") or 0.0)
                cnt = int(m.get("matched_signal") or m.get("signal_sites") or m.get("count") or 0)
                bm_obj = m.get("best_match") or m.get("match") or m.get("tf") or ""
                if isinstance(bm_obj, dict):
                    tf_guess = str(bm_obj.get("name", bm_obj.get("motif", "")))
                elif isinstance(bm_obj, list) and bm_obj:
                    tf_guess = str(bm_obj[0].get("name", bm_obj[0])) if isinstance(bm_obj[0], dict) else str(bm_obj[0])
                else:
                    tf_guess = str(bm_obj)
                ms.append(dict(seed=seed, consensus=cons, z=round(z, 2), fold=round(fold, 2), count=cnt, tf_match=tf_guess))
            autoseed_summary[label] = ms
            print(f"  {label:22s}: {len(ms)} de novo motifs -> " +
                  ", ".join(f"{x['consensus']}[{x['tf_match'] or '?'}](z={x['z']:.1f}, {x['fold']:.1f}x)" for x in ms[:5]), flush=True)
        except Exception as exc:
            print(f"  {label:22s}: autoseed note: {exc}", flush=True)
            autoseed_summary[label] = []

    # =========================================================================
    # 3. EXACT TSS-POSITIONAL PROFILING (`tm.scan_tss`, -250..+150 bp)
    # =========================================================================
    print("\n[3/4] Running `tss_motif.scan_tss` positional profiles (-250..+150 bp around TSS)...", flush=True)
    panel = pick_representative_motifs(all_mnames)
    # Also add top single motifs discovered from RP_vs_RiBi and RiBi_vs_Control if not covered
    panel_names = list(panel.values())
    panel_labels = list(panel.keys())
    print("  Representative motif panel:", {k: v for k, v in panel.items()}, flush=True)

    tss_profiles = {}  # cls -> label -> {pos_bins, rate_per_10bp, peak_pos, peak_rate}
    for cls in ["RP", "RiBi", "PPRC1_only", "PGC1_AB", "Control"]:
        st = tm.scan_tss(fa_full[cls], posbase=0, pos=500, motifs=panel_names, frac=0.85, window=250, threads=4)
        positions = np.asarray(st["positions"])  # -250..+250 (no 0)
        # Sum both strands for site rate!
        site = np.nan_to_num(st["site"], nan=0.0).sum(axis=1)  # (n_motifs, n_pos)
        raw = np.asarray(st["raw"]).sum(axis=1)                # (n_motifs, n_pos)
        tss_profiles[cls] = {}
        # Bin into 20-bp windows across [-240, +160]
        edges = list(range(-240, 161, 20))
        centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(edges) - 1)]
        for mi, lbl in enumerate(panel_labels):
            rates = []
            for a, b in zip(edges[:-1], edges[1:]):
                mask = (positions >= a) & (positions < b)
                # Expected hits per promoter in this 20-bp bin
                rates.append(round(float(site[mi, mask].sum()), 4))
            # Exact peak position in [-200, +100]
            core_m = (positions >= -200) & (positions <= 100)
            core_pos = positions[core_m]
            # 15-bp smoothed peak
            core_s = np.convolve(site[mi, core_m], np.ones(15), mode="same")
            pk_i = int(np.argmax(core_s))
            tss_profiles[cls][lbl] = dict(
                motif=panel_names[mi],
                centers=centers,
                bin20_hits_per_prom=rates,
                total_hits_m200_p100=round(float(site[mi, core_m].sum()), 4),
                peak_pos_bp=int(core_pos[pk_i]),
                peak_15bp_rate=round(float(core_s[pk_i]), 4),
            )

    print("\n  Exact TSS-Proximal (-200..+100 bp) Hits/Promoter & Peak Position (bp relative to TSS):")
    print(f"  {'TF Family':11s} | {'RP (pk bp)':>16s} | {'RiBi (pk bp)':>16s} | {'PPRC1 (pk bp)':>16s} | {'PGC1AB (pk bp)':>16s} | {'Ctrl (pk bp)':>16s}")
    for lbl in panel_labels:
        vals = []
        for cls in ["RP", "RiBi", "PPRC1_only", "PGC1_AB", "Control"]:
            d = tss_profiles[cls][lbl]
            vals.append(f"{d['total_hits_m200_p100']:5.2f} ({d['peak_pos_bp']:+4d})")
        print(f"  {lbl:11s} | {vals[0]:>16s} | {vals[1]:>16s} | {vals[2]:>16s} | {vals[3]:>16s} | {vals[4]:>16s}", flush=True)

    # =========================================================================
    # 4. PER-PROMOTER & CROSS-SPECIES QUANTIFICATION + PPRC1 DEEP DISSECTION
    # =========================================================================
    print("\n[4/4] Per-promoter & cross-species motifscan audit + PPRC1 promoter map across 7 mammals...", flush=True)
    # Scan all proximal promoters (-350..+100) with our panel via `scan_genome`
    gscan = tm.scan_genome(fa_all_prox, motifs=panel_names, frac=0.85, threads=4)
    hits = gscan["hits"]
    chroms = gscan["chroms"]
    # Build hit count matrix: prox_id -> label -> list of relative TSS positions (pos - 350)
    prom_hits = {pid: {lbl: [] for lbl in panel_labels} for pid, _ in all_prox_records}
    for h in hits:
        pid = chroms[int(h["chrom"])]
        lbl = panel_labels[int(h["motif"])]
        rel_tss = int(h["start"]) - 350
        prom_hits[pid][lbl].append(rel_tss)

    # Per-species class means & Control-subtracted deltas + Mass/Lifespan Spearman correlations!
    species_matrix = {}  # cls -> sp -> {lbl: mean_count}
    for cls in ["RP", "RiBi", "PPRC1_only", "PGC1_AB", "Control"]:
        species_matrix[cls] = {}
        for sp in SP_KEYS:
            pids = [pid for pid, m in rec_meta.items() if m["cls"] == cls and m["sp"] == sp]
            species_matrix[cls][sp] = {}
            for lbl in panel_labels:
                vals = [len(prom_hits[pid][lbl]) for pid in pids]
                species_matrix[cls][sp][lbl] = round(float(np.mean(vals)), 4) if vals else None

    # Control-subtracted cross-species correlations with log10(Mass) and log10(Lifespan)
    # AND Mouse vs Long-Lived/Large mammals (Human, Bat, NakedMoleRat, Elephant, BlueWhale)
    evo_corr = {}
    for cls in ["RP", "RiBi", "PPRC1_only"]:
        evo_corr[cls] = {}
        for lbl in panel_labels:
            xs_m, xs_l, ys_raw, ys_adj = [], [], [], []
            for sp in SP_KEYS:
                v_c = species_matrix[cls][sp][lbl]
                v_ctrl = species_matrix["Control"][sp][lbl]
                if v_c is not None and v_ctrl is not None:
                    xs_m.append(math.log10(SP_MASS[sp]))
                    xs_l.append(math.log10(SP_LIFE[sp]))
                    ys_raw.append(v_c)
                    ys_adj.append(v_c - v_ctrl)
            if len(ys_adj) >= 5 and np.std(ys_adj) > 1e-9:
                rm, pm = spearmanr(xs_m, ys_adj)
                rl, pl = spearmanr(xs_l, ys_adj)
                mouse_adj = (species_matrix[cls]["mus_musculus"][lbl] or 0.0) - (species_matrix["Control"]["mus_musculus"][lbl] or 0.0)
                human_adj = (species_matrix[cls]["homo_sapiens"][lbl] or 0.0) - (species_matrix["Control"]["homo_sapiens"][lbl] or 0.0)
                whale_adj = (species_matrix[cls]["balaenoptera_musculus"][lbl] or 0.0) - (species_matrix["Control"]["balaenoptera_musculus"][lbl] or 0.0)
                eleph_adj = (species_matrix[cls]["loxodonta_africana"][lbl] or 0.0) - (species_matrix["Control"]["loxodonta_africana"][lbl] or 0.0)
                evo_corr[cls][lbl] = dict(
                    rho_mass_ctrl_adj=round(float(rm), 3), p_mass=round(float(pm), 4),
                    rho_life_ctrl_adj=round(float(rl), 3), p_life=round(float(pl), 4),
                    mouse_adj=round(float(mouse_adj), 3),
                    human_adj=round(float(human_adj), 3),
                    elephant_adj=round(float(eleph_adj), 3),
                    whale_adj=round(float(whale_adj), 3),
                )

    # Detailed PPRC1 promoter architecture across all 7 mammals!
    pprc1_species_detail = {}
    print("\n  === PPRC1 PROMOTER MAP ACROSS 7 MAMMALS (-350..+100 bp, motifscan frac=0.85) ===")
    for sp in SP_KEYS:
        rec = promoters.get("PPRC1", {}).get(sp)
        if not rec:
            print(f"  {SP_SHORT[sp]:13s}: (missing ortholog)")
            continue
        seq = rec["seq"]
        prox = seq[650:1100]
        L = max(len(prox) - prox.count("N"), 1)
        gc = (prox.count("G") + prox.count("C")) / L
        c_f = prox.count("C") / L; g_f = prox.count("G") / L
        cpg_oe = (prox.count("CG") / max(L - 1, 1)) / max(c_f * g_f, 1e-6)
        pid = f"PPRC1_only__PPRC1__{SP_SHORT[sp]}"
        hmap = {lbl: sorted(prom_hits[pid][lbl]) for lbl in panel_labels if prom_hits[pid][lbl]}
        pprc1_species_detail[SP_SHORT[sp]] = dict(
            region=rec["region"],
            gc_prox=round(gc, 4),
            cpg_oe=round(cpg_oe, 3),
            motif_positions_rel_tss=hmap,
        )
        hits_str = ", ".join(f"{k}({len(v)}@{v[:3]})" for k, v in hmap.items())
        print(f"  {SP_SHORT[sp]:13s} | GC={gc:.3f} CpG={cpg_oe:.2f} | {hits_str}", flush=True)

    # Also compute per-promoter Mann-Whitney U tests across classes (gene-averaged across species -> N=18 RP, 18 RiBi, 12 Ctrl)
    gene_means = defaultdict(lambda: defaultdict(list))
    for pid, meta in rec_meta.items():
        for lbl in panel_labels:
            gene_means[(meta["cls"], meta["gene"])][lbl].append(len(prom_hits[pid][lbl]))
    mwu_tests = {}
    for lbl in panel_labels:
        rp_v = [float(np.mean(gene_means[("RP", g)][lbl])) for g in GENE_SETS["RP"] if ("RP", g) in gene_means]
        rb_v = [float(np.mean(gene_means[("RiBi", g)][lbl])) for g in GENE_SETS["RiBi"] if ("RiBi", g) in gene_means]
        ct_v = [float(np.mean(gene_means[("Control", g)][lbl])) for g in GENE_SETS["Control"] if ("Control", g) in gene_means]
        pp_v = [float(np.mean(gene_means[("PPRC1_only", g)][lbl])) for g in GENE_SETS["PPRC1_only"] if ("PPRC1_only", g) in gene_means]
        _, p_rp_rb = mannwhitneyu(rp_v, rb_v, alternative="two-sided") if (rp_v and rb_v) else (0, 1.0)
        _, p_rp_ct = mannwhitneyu(rp_v, ct_v, alternative="two-sided") if (rp_v and ct_v) else (0, 1.0)
        _, p_rb_ct = mannwhitneyu(rb_v, ct_v, alternative="two-sided") if (rb_v and ct_v) else (0, 1.0)
        mwu_tests[lbl] = dict(
            RP_mean=round(float(np.mean(rp_v)), 3),
            RiBi_mean=round(float(np.mean(rb_v)), 3),
            PPRC1_mean=round(float(np.mean(pp_v)), 3) if pp_v else None,
            Control_mean=round(float(np.mean(ct_v)), 3),
            p_RP_vs_RiBi=round(float(p_rp_rb), 5),
            p_RP_vs_Ctrl=round(float(p_rp_ct), 5),
            p_RiBi_vs_Ctrl=round(float(p_rb_ct), 5),
        )

    # Save JSON
    report = dict(
        tss_motif_version=tm.__version__,
        n_database_motifs=len(all_mnames),
        n_promoters_per_class={k: len(v) for k, v in prox_by_cls.items()},
        motif_panel=panel,
        known_motifs_1987=known_results,
        autoseed_denovo=autoseed_summary,
        tss_positional_profiles=tss_profiles,
        gene_level_mwu=mwu_tests,
        species_class_matrix=species_matrix,
        species_evo_ctrl_adj_corr=evo_corr,
        pprc1_7mammal_map=pprc1_species_detail,
    )
    json_path = os.path.join(OUT_DIR, "stage6c_motifscan_rp_ribi_pprc1.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # =========================================================================
    # FIGURE: 4-PANEL MOTIFSCAN RP / RiBi / PPRC1 COMPARATIVE FIGURE
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=160)
    fig.suptitle(
        "Stage 6C: motifscan (1,987 HT-SELEX/JASPAR PWMs + De Novo Autoseed) — RP vs. RiBi vs. PPRC1 across 7 Mammals",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # Panel A: RP vs RiBi Head-to-Head Enrichment (top + and - TF families from 1,987 PWMs)
    ax = axes[0, 0]
    rp_rb_pos = known_results["RP_vs_RiBi"]["enriched"][:7]
    rp_rb_neg = known_results["RP_vs_RiBi"]["depleted"][:7]
    items = rp_rb_pos + list(reversed(rp_rb_neg))
    lbls = [f"{x['tf']} ({x['fold']:.2f}x)" for x in items]
    zs = [x["z"] for x in items]
    cols = ["#d62728" if z > 0 else "#1f77b4" for z in zs]
    y_pos = np.arange(len(items))
    ax.barh(y_pos, zs, color=cols, alpha=0.88)
    ax.axvline(0, color="black", lw=1.0)
    ax.set_yticks(y_pos); ax.set_yticklabels(lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Poisson Excess Z-score (RP > RiBi positive; RiBi > RP negative)", fontsize=9)
    ax.set_title("A. Direct 1,987-PWM Contrast: RP (+) vs. RiBi (-)", fontweight="bold", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Exact TSS-Anchored Positional Profiles (-240..+160 bp) for 5 Hallmark TFs!
    ax = axes[0, 1]
    key_tfs = [k for k in ["YY1", "GABPA_ETS", "BANP_jasp", "MYC", "ZNF143"] if k in panel_labels][:5]
    cls_styles = [("RP", "#d62728", "-", 2.2), ("RiBi", "#1f77b4", "-", 2.2), ("PPRC1_only", "#2ca02c", "--", 2.4), ("Control", "#7f7f7f", ":", 1.8)]
    # Plot YY1 & GABPA & MYC & NRF1 as stacked small offset curves (normalized per TF)
    for idx_t, tfk in enumerate(key_tfs):
        offset = idx_t * 1.35
        ax.axhline(offset, color="#cccccc", lw=0.7)
        ax.text(-235, offset + 0.85, tfk, fontsize=8.5, fontweight="bold", color="#222222")
        max_v = max(max(tss_profiles[c][tfk]["bin20_hits_per_prom"]) for c in ["RP", "RiBi", "PPRC1_only", "Control"]) + 1e-6
        for cname, col, ls, lw in cls_styles:
            d = tss_profiles[cname][tfk]
            ys = offset + np.asarray(d["bin20_hits_per_prom"]) / max_v * 1.05
            ax.plot(d["centers"], ys, color=col, ls=ls, lw=lw, label=(cname if idx_t == 0 else None))
    ax.axvline(0, color="black", lw=1.2, ls="--", alpha=0.7)
    ax.text(4, len(key_tfs) * 1.35 - 0.1, "TSS (+1)", fontsize=8.5, fontweight="bold")
    ax.set_xlim(-240, 160); ax.set_ylim(-0.1, len(key_tfs) * 1.35 + 0.15)
    ax.set_yticks([])
    ax.set_xlabel("Position relative to canonical TSS (bp, 20-bp bins)", fontsize=9)
    ax.set_title("B. Exact TSS-Positional Grammar (`tm.scan_tss`)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Panel C: Gene-Class Mean Motif Density (-350..+100 bp) across Key TFs
    ax = axes[1, 0]
    show_tfs = [k for k in ["BANP_jasp", "ZNF143", "THAP11", "YY1", "GABPA_ETS", "MYC", "USF1", "NRF1", "CREB1", "ATF4", "SP1", "SP2"] if k in mwu_tests]
    x = np.arange(len(show_tfs))
    w = 0.20
    for j, (cname, col, label) in enumerate([
        ("RP_mean", "#d62728", "RP (18 genes)"),
        ("RiBi_mean", "#1f77b4", "RiBi (18 genes)"),
        ("PPRC1_mean", "#2ca02c", "PPRC1 (7 spp)"),
        ("Control_mean", "#8c8c8c", "Housekeeping Ctrl"),
    ]):
        vals = [mwu_tests[t][cname] or 0.0 for t in show_tfs]
        ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=label)
    ax.set_xticks(x); ax.set_xticklabels(show_tfs, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean motifscan hits per promoter (-350..+100 bp)", fontsize=9)
    ax.set_title("C. Motif Architecture: RP vs. RiBi vs. PPRC1 vs. Control", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Cross-Species PPRC1 Promoter Motif Map (7 Mammals ordered by Body Mass!)
    ax = axes[1, 1]
    sp_ordered = sorted(SPECIES, key=lambda s: s[2])  # Bat, Mouse, NMR, Human, Cow, Elephant, BlueWhale
    pprc_tfs = [k for k in ["ZNF143", "THAP11", "BANP_jasp", "MYC", "USF1", "CREB1", "NRF1", "YY1", "SP1"] if k in panel_labels]
    tf_colors = plt.cm.tab10(np.linspace(0, 0.9, len(pprc_tfs)))
    tf_cmap = {k: tf_colors[i] for i, k in enumerate(pprc_tfs)}
    y_ticks, y_lbls = [], []
    for yi, (sp_key, sp_sh, mass, life) in enumerate(sp_ordered):
        y_ticks.append(yi)
        det = pprc1_species_detail.get(sp_sh)
        cpg_s = f"CpG={det['cpg_oe']:.2f}" if det else "n/a"
        y_lbls.append(f"{sp_sh}\n({mass/1000:.2g}kg, {life:.0f}y, {cpg_s})")
        ax.axhline(yi, color="#e0e0e0", lw=1.0, zorder=1)
        if not det:
            continue
        hmap = det["motif_positions_rel_tss"]
        for ti, tfk in enumerate(pprc_tfs):
            pts = hmap.get(tfk, [])
            if pts:
                jitter = (ti - len(pprc_tfs) / 2.0) * 0.065
                ax.scatter(pts, [yi + jitter] * len(pts), s=52, color=tf_cmap[tfk],
                           edgecolors="black", linewidths=0.4, zorder=3,
                           label=(tfk if yi == 0 else None))
    # Ensure legend has all plotted TFs cleanly
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=tf_cmap[k],
                          markeredgecolor="black", markersize=7, label=k) for k in pprc_tfs]
    ax.axvline(0, color="black", lw=1.2, ls="--", alpha=0.8)
    ax.set_yticks(y_ticks); ax.set_yticklabels(y_lbls, fontsize=7.8)
    ax.set_xlim(-360, 110)
    ax.set_xlabel("Exact motifscan hit position relative to PPRC1 TSS (bp)", fontsize=9)
    ax.set_title("D. PPRC1 Promoter Motif Architecture Across 7 Mammals (by Mass)", fontweight="bold", fontsize=10.5)
    ax.legend(handles=handles, ncol=3, fontsize=7.2, loc="upper left", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = os.path.join(OUT_DIR, "stage6c_motifscan_rp_ribi_pprc1.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved Stage 6C JSON -> {json_path}", flush=True)
    print(f"Saved Stage 6C Figure -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
