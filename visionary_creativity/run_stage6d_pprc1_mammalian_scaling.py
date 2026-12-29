"""Stage 6D: Phylogenetic & Allometric Audit of `PPRC1` Promoter Scaling Across Placental Mammals.

Tests whether the 7-mammal `PPRC1` promoter scaling (`MYC/USF1 -30 bp -- ZNF143/THAP11 [0, +66, +93 bp] -- BANP +18 bp`
+ CpG O/E scaling with Body Mass & Lifetime Cell Divisions) is:
  (A) True evolutionary convergence with Body Mass / Lifetime Stem-Cell Divisions, OR
  (B) Clade-specific loss (e.g., Muridae / Rodentia / Glires) confounded by body size in 7 species!

Method:
  1. Fetches 1-to-1 mammalian orthologs of human `PPRC1` (`ENSG00000148840`) from Ensembl REST API.
  2. Joins every species to real AnAge HAGR life-history traits (`anage_data.txt`):
       Adult Weight (g), Maximum Longevity (yr), Developmental Maturity (d),
       Lifetime Cell-Division Load (`Mass * Lifespan` & Kleiber `Mass^0.75 * Lifespan`),
       and Taxonomic Order (Rodentia, Lagomorpha, Primates, Chiroptera, Eulipotyphla/Afrosoricida,
       Carnivora, Artiodactyla/Cetacea, Perissodactyla, Proboscidea, etc.).
  3. Fetches strand-oriented canonical TSS promoters (-1000..+200 bp) for all matched mammals (cached).
  4. Scans EVERY `PPRC1` promoter with `motifscan` (`tss_motif` v1.11.0) on the core cassette motifs
     (`BANP`, `ZNF143`, `THAP11`, `MYC`, `USF1`, `CREB1`, `YY1`, `SP1`, `GABPA`) + checks exact
     synteny/spacing of the `MYC/USF1 (-30) -- ZNF143 #1 (0) -- BANP (+18) -- ZNF143 #2 (+66) -- #3 (+93)` cassette!
  5. Evaluates BOTH all-mammal Spearman correlations AND **within-clade / non-rodent / phylogenetically stratified tests**
     (e.g., Tiny Non-Rodents vs. Large Rodents vs. Giants!) so phylogenetic confounding is exposed cleanly.
"""
import csv
import json
import math
import os
import sys
import tempfile
import time
import urllib.request
import urllib.error
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/motifscan")
import tss_motif as tm

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
ANAGE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data/anage_data.txt"
CACHE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data/pprc1_mammals_all_cache.json"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage6d_pprc1_scaling")
os.makedirs(OUT_DIR, exist_ok=True)


def http_json(url, data=None, retries=3):
    for a in range(retries):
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
                time.sleep(1.0 * (a + 1))
        except Exception:
            time.sleep(1.0 * (a + 1))
    return None


def load_anage_mammals():
    """Map lowercase `genus_species` -> AnAge mammalian life-history dict."""
    out = {}
    with open(ANAGE_PATH, "r", encoding="utf-8", errors="replace") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for row in rdr:
            if row.get("Class") != "Mammalia":
                continue
            g = (row.get("Genus") or "").strip().lower()
            s = (row.get("Species") or "").strip().lower()
            if not g or not s:
                continue
            key = f"{g}_{s}"
            try:
                mass = float(row["Adult weight (g)"]) if row.get("Adult weight (g)") else None
            except ValueError:
                mass = None
            try:
                life = float(row["Maximum longevity (yrs)"]) if row.get("Maximum longevity (yrs)") else None
            except ValueError:
                life = None
            if mass and life and mass > 0 and life > 0:
                out[key] = dict(
                    common=row.get("Common name", key),
                    order=row.get("Order", "Unknown"),
                    family=row.get("Family", "Unknown"),
                    mass_g=mass,
                    life_yr=life,
                )
    return out


def match_anage(ensembl_sp: str, anage: dict):
    """Match Ensembl species slug (e.g., `heterocephalus_glaber_female`, `canis_lupus_familiaris`) to AnAge."""
    if ensembl_sp in anage:
        return anage[ensembl_sp]
    parts = ensembl_sp.split("_")
    if len(parts) >= 2:
        k2 = f"{parts[0]}_{parts[1]}"
        if k2 in anage:
            return anage[k2]
    # Alias fallback for domestic/renamed slugs
    aliases = {
        "mus_spretus": "mus_spretus",
        "cricetulus_griseus_chok1gshd": "cricetulus_griseus",
        "cricetulus_griseus_crigri": "cricetulus_griseus",
        "cricetulus_griseus_picr": "cricetulus_griseus",
        "microtus_ochrogaster": "microtus_ochrogaster",
        "ictidomys_tridecemlineatus": "spermophilus_tridecemlineatus",
        "spermophilus_dauricus": "spermophilus_dauricus",
        "nannospalax_galili": "spalax_ehrenbergi",
        "fukomys_damarensis": "cryptomys_damarensis",
        "peromyscus_maniculatus_bairdii": "peromyscus_maniculatus",
        "monodelphis_domestica": "monodelphis_domestica",
        "sarcophilus_harrisii": "sarcophilus_harrisii",
        "ornithorhynchus_anatinus": "ornithorhynchus_anatinus",
        "balaenoptera_musculus": "balaenoptera_musculus",
        "physeter_catodon": "physeter_catodon",
        "delphinapterus_leucas": "delphinapterus_leucas",
        "tursiops_truncatus": "tursiops_truncatus",
        "monodon_monoceros": "monodon_monoceros",
        "sorex_araneus": "sorex_araneus",
        "erinaceus_europaeus": "erinaceus_europaeus",
        "echinops_telfairi": "echinops_telfairi",
        "tupaia_belangeri": "tupaia_belangeri",
        "microcebus_murinus": "microcebus_murinus",
        "ochotona_princeps": "ochotona_princeps",
        "castor_canadensis": "castor_canadensis",
        "cavia_porcellus": "cavia_porcellus",
        "cavia_aperea": "cavia_aperea",
        "chinchilla_lanigera": "chinchilla_lanigera",
        "octodon_degus": "octodon_degus",
        "marmota_marmota_marmota": "marmota_marmota",
        "sciurus_vulgaris": "sciurus_vulgaris",
        "oryctolagus_cuniculus": "oryctolagus_cuniculus",
        "mustela_putorius_furo": "mustela_putorius",
    }
    if ensembl_sp in aliases and aliases[ensembl_sp] in anage:
        return anage[aliases[ensembl_sp]]
    return None


def fetch_all_mammalian_pprc1(anage: dict):
    if os.path.exists(CACHE_PATH):
        print(f"Loading cached PPRC1 mammalian promoters -> {CACHE_PATH}", flush=True)
        return json.load(open(CACHE_PATH))

    print("Fetching human PPRC1 (ENSG00000148840) orthologs across ALL Ensembl mammals...", flush=True)
    hu = http_json("https://rest.ensembl.org/lookup/symbol/homo_sapiens/PPRC1?expand=1")
    hu_id = hu["id"]
    hom = http_json(f"https://rest.ensembl.org/homology/id/human/{hu_id}?type=orthologues;sequence=none")
    by_sp = {"homo_sapiens": (hu_id, True)}
    for h in hom["data"][0].get("homologies", []):
        sp = h["target"]["species"]
        # Keep only species present in AnAge Mammalia (deduplicate strains like mus_musculus_129s1... -> keep canonical!)
        if sp.startswith("mus_musculus_") or sp.startswith("rattus_norvegicus_") or sp.startswith("sus_scrofa_") or sp.startswith("bos_taurus_"):
            continue
        if sp.startswith("cricetulus_griseus_") and sp != "cricetulus_griseus_picr":
            continue
        if sp == "heterocephalus_glaber_male":
            continue
        if match_anage(sp, anage) is None:
            continue
        is_1to1 = (h.get("type") == "ortholog_one2one")
        if sp not in by_sp or (is_1to1 and not by_sp[sp][1]):
            by_sp[sp] = (h["target"]["id"], is_1to1)

    print(f"  Matched {len(by_sp)} AnAge mammals with Ensembl PPRC1 orthologs!", flush=True)
    all_ids = [v[0] for v in by_sp.values()]
    id_to_sp = {v[0]: k for k, v in by_sp.items()}

    # Batch lookup TSS coordinates (chunk by 25 with expand=1 so Ensembl stays fast!)
    records = {}
    for i0 in range(0, len(all_ids), 25):
        chunk = all_ids[i0:i0 + 25]
        res = http_json("https://rest.ensembl.org/lookup/id?expand=1", data={"ids": chunk}) or {}
        for gid, info in res.items():
            if not isinstance(info, dict) or "seq_region_name" not in info:
                continue
            sp = id_to_sp.get(gid, info.get("species"))
            tss = info["start"] if info["strand"] == 1 else info["end"]
            for tr in info.get("Transcript", []):
                if tr.get("is_canonical") == 1:
                    tss = tr["start"] if tr["strand"] == 1 else tr["end"]
                    break
            st = int(info["strand"])
            s0, s1 = (max(1, int(tss) - 1000), int(tss) + 200) if st == 1 else (max(1, int(tss) - 200), int(tss) + 1000)
            reg_str = f"{info['seq_region_name']}:{s0}..{s1}:{st}"
            records[sp] = dict(gid=gid, region=reg_str, strand=st, tss=int(tss))
        time.sleep(0.1)

    # Fetch sequences (individual GET per species is 1 call per species -> ~50 calls total, ~15s!)
    final = {}
    for sp, rec in sorted(records.items()):
        sq_obj = http_json(f"https://rest.ensembl.org/sequence/region/{sp}/{rec['region']}")
        if isinstance(sq_obj, dict):
            seq = sq_obj.get("seq", "").upper()
            if len(seq) >= 1100 and seq.count("N") < 80:
                meta = match_anage(sp, anage)
                final[sp] = dict(**rec, seq=seq, anage=meta)
        time.sleep(0.05)

    with open(CACHE_PATH, "w") as f:
        json.dump(final, f)
    print(f"  Cached {len(final)} complete mammalian PPRC1 promoters -> {CACHE_PATH}", flush=True)
    return final


def superclade(order: str) -> str:
    o = order.lower()
    if o in ("rodentia", "lagomorpha"):
        return "Glires (Rodents/Rabbits)"
    if o in ("primates", "scandentia", "dermoptera"):
        return "Euarchonta (Primates)"
    if o in ("cetacea", "artiodactyla", "perissodactyla", "carnivora", "chiroptera", "eulipotyphla", "soricomorpha", "erinaceomorpha", "pholidota"):
        return "Laurasiatheria"
    if o in ("proboscidea", "afrosoricida", "macroscelidea", "hyracoidea", "sirenia", "tubulidentata", "cingulata", "pilosa"):
        return "Atlantogenata (Afrotheria/Xenarthra)"
    return "Marsupial/Monotreme"


def main():
    anage = load_anage_mammals()
    pprc1 = fetch_all_mammalian_pprc1(anage)

    # Write proximal (-350..+100 bp) FASTA for motifscan
    tmp = tempfile.mkdtemp(prefix="stage6d_pprc1_")
    fa_prox = os.path.join(tmp, "pprc1_prox.fa")
    # Also scan wider -500..+150 bp in case TSS annotation varies by +/- 100 bp across assemblies!
    fa_wide = os.path.join(tmp, "pprc1_wide.fa")
    sps = sorted(pprc1.keys())
    with open(fa_prox, "w") as fp, open(fa_wide, "w") as fw:
        for sp in sps:
            seq = pprc1[sp]["seq"]
            fp.write(f">{sp}\n{seq[650:1100]}\n")
            fw.write(f">{sp}\n{seq[500:1150]}\n")

    panel = {
        "BANP":   "MA2503.1_Banp",
        "ZNF143": "MA0088.3_ZNF143",
        "THAP11": "MA1573.2_Thap11",
        "MYC":    "MA0147.4_MYC",
        "USF1":   "USF1_dimeric_HT-SELEX_ID-3120",
        "CREB1":  "CREB1_dimeric_HT-SELEX_ID-3183",
        "YY1":    "YY1_monomeric_HT-SELEX_ID-3884",
        "SP1":    "MA0079.5_SP1",
        "GABPA":  "GABPA_monomeric_HT-SELEX_ID-0116",
    }
    plabels = list(panel.keys())
    pnames = list(panel.values())

    # Scan on BOTH -350..+100 (prox) and -500..+150 (wide -> robust to TSS annotation offset!)
    gs_prox = tm.scan_genome(fa_prox, motifs=pnames, frac=0.85, threads=4)
    gs_wide = tm.scan_genome(fa_wide, motifs=pnames, frac=0.85, threads=4)

    def _collect(gs, offset):
        out = {sp: {lbl: [] for lbl in plabels} for sp in sps}
        ch = gs["chroms"]
        for h in gs["hits"]:
            sp = ch[int(h["chrom"])]
            lbl = plabels[int(h["motif"])]
            out[sp][lbl].append(int(h["start"]) - offset)
        # Collapse palindromic double-strand duplicates within 4 bp for clean site counts!
        dedup = {}
        for sp in sps:
            dedup[sp] = {}
            for lbl in plabels:
                pts = sorted(out[sp][lbl])
                uniq = []
                for p in pts:
                    if not uniq or p - uniq[-1] > 4:
                        uniq.append(p)
                dedup[sp][lbl] = uniq
        return out, dedup

    raw_prox, uniq_prox = _collect(gs_prox, 350)
    raw_wide, uniq_wide = _collect(gs_wide, 500)

    # Assemble per-species table
    rows = []
    for sp in sps:
        rec = pprc1[sp]
        an = rec["anage"]
        seq = rec["seq"]
        prox = seq[650:1100]
        L = max(len(prox) - prox.count("N"), 1)
        gc = (prox.count("G") + prox.count("C")) / L
        cf = prox.count("C") / L; gf = prox.count("G") / L
        cpg_oe = (prox.count("CG") / max(L - 1, 1)) / max(cf * gf, 1e-6)

        # Check exact syntenic cassette on wide window (-500..+150):
        # ZNF143 array + BANP within +12..+26 bp of a ZNF143 + MYC/USF1 within -40..-20 bp of same ZNF143!
        z_pts = uniq_wide[sp]["ZNF143"]
        b_pts = uniq_wide[sp]["BANP"]
        m_pts = uniq_wide[sp]["MYC"] + uniq_wide[sp]["USF1"]
        has_banp_syntenic = int(any(10 <= (bp - zp) <= 28 for zp in z_pts for bp in b_pts))
        has_myc_syntenic  = int(any(-38 <= (mp - zp) <= -20 for zp in z_pts for mp in m_pts))
        # Direct exact CGCG/CACGTG sequence check in -500..+150 as well
        wide_seq = seq[500:1150]
        has_exact_cacgtg = int("CACGTG" in wide_seq)
        has_exact_tcgcga = int("TCGCGA" in wide_seq)

        mass = float(an["mass_g"])
        life = float(an["life_yr"])
        sc = superclade(an["order"])
        rows.append(dict(
            species=sp,
            common=an["common"],
            order=an["order"],
            family=an["family"],
            superclade=sc,
            mass_g=mass,
            log10_mass=round(math.log10(mass), 3),
            life_yr=life,
            log10_life=round(math.log10(life), 3),
            log10_div_ML=round(math.log10(mass * life), 3),
            log10_div_kleiber=round(math.log10((mass ** 0.75) * life), 3),
            gc_prox=round(gc, 4),
            cpg_oe=round(cpg_oe, 3),
            # Unique site counts in -500..+150 (robust to +/- 100 bp TSS annotation offset!)
            BANP_sites=len(uniq_wide[sp]["BANP"]),
            ZNF143_sites=len(uniq_wide[sp]["ZNF143"]),
            THAP11_sites=len(uniq_wide[sp]["THAP11"]),
            MYC_sites=len(uniq_wide[sp]["MYC"]),
            USF1_sites=len(uniq_wide[sp]["USF1"]),
            CREB1_sites=len(uniq_wide[sp]["CREB1"]),
            YY1_sites=len(uniq_wide[sp]["YY1"]),
            SP1_sites=len(uniq_wide[sp]["SP1"]),
            GABPA_sites=len(uniq_wide[sp]["GABPA"]),
            has_banp_syntenic=has_banp_syntenic,
            has_myc_syntenic=has_myc_syntenic,
            has_exact_cacgtg=has_exact_cacgtg,
            has_exact_tcgcga=has_exact_tcgcga,
            BANP_prox_raw=len(raw_prox[sp]["BANP"]),
            MYC_prox_raw=len(raw_prox[sp]["MYC"]),
            ZNF143_pos=uniq_wide[sp]["ZNF143"],
            BANP_pos=uniq_wide[sp]["BANP"],
            MYC_pos=uniq_wide[sp]["MYC"],
        ))

    # Keep placental mammals for primary scaling analysis (also report marsupials/monotremes separately!)
    placentals = [r for r in rows if r["superclade"] != "Marsupial/Monotreme"]
    rodents = [r for r in placentals if r["order"] == "Rodentia"]
    non_rodents = [r for r in placentals if r["order"] != "Rodentia"]
    laurasiatheria = [r for r in placentals if r["superclade"] == "Laurasiatheria"]
    primates = [r for r in placentals if r["order"] == "Primates"]

    print(f"\n=== PPRC1 MAMMALIAN SCALING AUDIT: N={len(rows)} total ({len(placentals)} placentals: "
          f"{len(rodents)} Rodents, {len(primates)} Primates, {len(laurasiatheria)} Laurasiatheria, "
          f"{len(non_rodents)} Non-Rodents) ===", flush=True)

    def corr_block(sub, label):
        out = {}
        if len(sub) < 5:
            return out
        xm = [r["log10_mass"] for r in sub]
        xl = [r["log10_life"] for r in sub]
        xd = [r["log10_div_kleiber"] for r in sub]
        print(f"\n[{label} (N={len(sub)})]")
        for feat in ["cpg_oe", "gc_prox", "BANP_sites", "MYC_sites", "has_banp_syntenic", "has_myc_syntenic",
                     "has_exact_cacgtg", "has_exact_tcgcga", "ZNF143_sites", "THAP11_sites", "CREB1_sites", "YY1_sites"]:
            ys = [r[feat] for r in sub]
            if np.std(ys) < 1e-9:
                continue
            rm, pm = spearmanr(xm, ys)
            rl, pl = spearmanr(xl, ys)
            rd, pd = spearmanr(xd, ys)
            out[feat] = dict(
                mean=round(float(np.mean(ys)), 3),
                rho_mass=round(float(rm), 3), p_mass=round(float(pm), 4),
                rho_life=round(float(rl), 3), p_life=round(float(pl), 4),
                rho_div=round(float(rd), 3),  p_div=round(float(pd), 4),
            )
            print(f"  {feat:18s} | mean={np.mean(ys):5.2f} | Mass={rm:+.3f}(p={pm:.4f}) | Life={rl:+.3f}(p={pl:.4f}) | Div={rd:+.3f}(p={pd:.4f})")
        return out

    stats = {
        "all_placentals": corr_block(placentals, "ALL PLACENTAL MAMMALS"),
        "non_rodents":    corr_block(non_rodents, "NON-RODENT PLACENTALS ONLY (Removing Rodentia!)"),
        "rodents_only":   corr_block(rodents, "RODENTS ONLY (Small Mouse/Rat -> Large Guinea Pig/Squirrel/Beaver/Marmot)"),
        "laurasiatheria": corr_block(laurasiatheria, "LAURASIATHERIA ONLY (Shrew/Hedgehog/Bat -> Cow/Whale)"),
        "primates_only":  corr_block(primates, "PRIMATES ONLY (Mouse Lemur -> Human/Gorilla)"),
    }

    # Print critical phylogenetic test cases:
    # (1) Tiny Non-Rodents (< 1 kg) vs (2) Large Rodents (>= 500 g) vs (3) Small Rodents (< 500 g) vs (4) Giants (>= 100 kg)
    tiny_nr = sorted([r for r in non_rodents if r["mass_g"] < 1000.0], key=lambda x: x["mass_g"])
    sm_rod  = sorted([r for r in rodents if r["mass_g"] < 500.0], key=lambda x: x["mass_g"])
    lg_rod  = sorted([r for r in rodents if r["mass_g"] >= 500.0], key=lambda x: x["mass_g"])
    giants  = sorted([r for r in placentals if r["mass_g"] >= 100000.0], key=lambda x: x["mass_g"])

    print("\n=== CRITICAL PHYLOGENETIC DISENTANGLEMENT GROUPS ===")
    for gname, grp in [
        ("Tiny Non-Rodents (<1 kg)", tiny_nr),
        ("Small Rodents (<500 g)", sm_rod),
        ("Large Rodents (>=500 g)", lg_rod),
        ("Large/Giant Non-Rodents (>=100 kg)", giants),
    ]:
        if not grp:
            continue
        print(f"\n  {gname} (n={len(grp)}): "
              f"CpG={np.mean([r['cpg_oe'] for r in grp]):.2f}, "
              f"BANP_syn={np.mean([r['has_banp_syntenic'] for r in grp])*100:.0f}%, "
              f"MYC_syn={np.mean([r['has_myc_syntenic'] for r in grp])*100:.0f}%, "
              f"CACGTG={np.mean([r['has_exact_cacgtg'] for r in grp])*100:.0f}%, "
              f"TCGCGA={np.mean([r['has_exact_tcgcga'] for r in grp])*100:.0f}%, "
              f"ZNF143={np.mean([r['ZNF143_sites'] for r in grp]):.1f}")
        for r in grp[:12]:
            print(f"    {r['common'][:24]:24s} ({r['order'][:12]:12s}) | {r['mass_g']:>10.1f}g {r['life_yr']:>5.1f}y | "
                  f"CpG={r['cpg_oe']:.2f} | ZNF143={r['ZNF143_sites']} BANP={r['BANP_sites']}(syn={r['has_banp_syntenic']}) "
                  f"MYC={r['MYC_sites']}(syn={r['has_myc_syntenic']}) CACGTG={r['has_exact_cacgtg']} TCGCGA={r['has_exact_tcgcga']}")

    # Superclade summary
    clade_summary = {}
    print("\n=== SUPERCLADE SUMMARY ===")
    for sc in ["Glires (Rodents/Rabbits)", "Euarchonta (Primates)", "Laurasiatheria", "Atlantogenata (Afrotheria/Xenarthra)", "Marsupial/Monotreme"]:
        sub = [r for r in rows if r["superclade"] == sc]
        if not sub:
            continue
        clade_summary[sc] = dict(
            n=len(sub),
            median_mass_g=round(float(np.median([r["mass_g"] for r in sub])), 1),
            cpg_oe=round(float(np.mean([r["cpg_oe"] for r in sub])), 3),
            banp_any_pct=round(float(np.mean([r["BANP_sites"] > 0 for r in sub])) * 100, 1),
            banp_syn_pct=round(float(np.mean([r["has_banp_syntenic"] for r in sub])) * 100, 1),
            myc_any_pct=round(float(np.mean([r["MYC_sites"] > 0 for r in sub])) * 100, 1),
            myc_syn_pct=round(float(np.mean([r["has_myc_syntenic"] for r in sub])) * 100, 1),
            znf143_mean=round(float(np.mean([r["ZNF143_sites"] for r in sub])), 2),
        )
        c = clade_summary[sc]
        print(f"  {sc:38s} (n={c['n']:2d}, med={c['median_mass_g']:>8.1f}g) | CpG={c['cpg_oe']:.2f} | "
              f"ZNF143={c['znf143_mean']:.1f} | BANP(any={c['banp_any_pct']:4.0f}%, syn={c['banp_syn_pct']:4.0f}%) | "
              f"MYC(any={c['myc_any_pct']:4.0f}%, syn={c['myc_syn_pct']:4.0f}%)")

    # Mann-Whitney U: Rodents vs Non-Rodents AND Tiny Non-Rodents vs Small Rodents!
    mwu_tests = {}
    for feat in ["cpg_oe", "BANP_sites", "MYC_sites", "has_banp_syntenic", "has_myc_syntenic", "has_exact_cacgtg", "has_exact_tcgcga"]:
        _, p_rod_nr = mannwhitneyu([r[feat] for r in rodents], [r[feat] for r in non_rodents], alternative="two-sided")
        p_tnr_sr = mannwhitneyu([r[feat] for r in tiny_nr], [r[feat] for r in sm_rod], alternative="two-sided")[1] if (tiny_nr and sm_rod) else 1.0
        p_lgr_smr = mannwhitneyu([r[feat] for r in lg_rod], [r[feat] for r in sm_rod], alternative="two-sided")[1] if (lg_rod and sm_rod) else 1.0
        mwu_tests[feat] = dict(
            p_rodents_vs_nonrodents=round(float(p_rod_nr), 6),
            p_tiny_nonrodent_vs_small_rodent=round(float(p_tnr_sr), 6),
            p_large_rodent_vs_small_rodent=round(float(p_lgr_smr), 6),
        )

    out_json = dict(
        n_total=len(rows),
        n_placentals=len(placentals),
        stats_by_group=stats,
        clade_summary=clade_summary,
        mwu_phylogenetic_tests=mwu_tests,
        species_rows=rows,
    )
    jpath = os.path.join(OUT_DIR, "stage6d_pprc1_mammalian_scaling.json")
    with open(jpath, "w") as f:
        json.dump(out_json, f, indent=2)

    # =========================================================================
    # FIGURE: 4-PANEL PHYLOGENETIC vs ALLOMETRIC DISENTANGLEMENT OF PPRC1 SCALING
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), dpi=160)
    fig.suptitle(
        f"Stage 6D: PPRC1 Promoter Scaling Across {len(placentals)} Placental Mammals — Body Size/Divisions vs. Rodent Lineage Loss",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    clade_colors = {
        "Glires (Rodents/Rabbits)": "#d62728",
        "Euarchonta (Primates)": "#9467bd",
        "Laurasiatheria": "#1f77b4",
        "Atlantogenata (Afrotheria/Xenarthra)": "#2ca02c",
    }

    # Panel A: PPRC1 CpG O/E vs log10(Lifetime Divisions) colored by Clade
    ax = axes[0, 0]
    for sc, col in clade_colors.items():
        sub = [r for r in placentals if r["superclade"] == sc]
        if sub:
            ax.scatter([r["log10_div_kleiber"] for r in sub], [r["cpg_oe"] for r in sub],
                       s=55, color=col, alpha=0.82, edgecolors="black", linewidths=0.4, label=f"{sc} (n={len(sub)})")
    # Annotate key anchor species
    key_ann = {"homo_sapiens": "Human", "mus_musculus": "Mouse", "balaenoptera_musculus": "BlueWhale",
               "loxodonta_africana": "Elephant", "myotis_lucifugus": "Bat", "sorex_araneus": "Shrew",
               "cavia_porcellus": "GuineaPig", "castor_canadensis": "Beaver", "heterocephalus_glaber_female": "NMR",
               "microcebus_murinus": "MouseLemur", "echinops_telfairi": "Tenrec", "marmota_marmota_marmota": "Marmot"}
    for r in placentals:
        if r["species"] in key_ann:
            ax.annotate(key_ann[r["species"]], (r["log10_div_kleiber"], r["cpg_oe"]),
                        xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight="bold")
    s_all = stats["all_placentals"]["cpg_oe"]
    s_nr  = stats["non_rodents"]["cpg_oe"]
    ax.set_xlabel("log10(Mass^0.75 x Lifespan)  [Lifetime Cell-Division Load]", fontsize=9)
    ax.set_ylabel("PPRC1 Proximal Promoter CpG O/E", fontsize=9)
    ax.set_title(f"A. PPRC1 CpG O/E vs. Division Load\nAll: rho={s_all['rho_div']:+.2f} (p={s_all['p_div']:.3g}) | Non-Rodents: rho={s_nr['rho_div']:+.2f} (p={s_nr['p_div']:.3g})",
                 fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: Syntenic Cassette Presence (BANP +18 bp & MYC/USF1 -30 bp) across 4 Disentanglement Groups!
    ax = axes[0, 1]
    grps = [
        (f"Small Rodents\n<500g (n={len(sm_rod)})", sm_rod),
        (f"Large Rodents\n>=500g (n={len(lg_rod)})", lg_rod),
        (f"Tiny Non-Rod.\n<1kg (n={len(tiny_nr)})", tiny_nr),
        (f"Giants\n>=100kg (n={len(giants)})", giants),
    ]
    x = np.arange(len(grps)); w = 0.25
    b_pct = [np.mean([r["has_banp_syntenic"] for r in g]) * 100 if g else 0 for _, g in grps]
    m_pct = [np.mean([r["has_myc_syntenic"] for r in g]) * 100 if g else 0 for _, g in grps]
    c_pct = [np.mean([r["has_exact_cacgtg"] for r in g]) * 100 if g else 0 for _, g in grps]
    ax.bar(x - w, b_pct, width=w, color="#2ca02c", alpha=0.88, label="Syntenic BANP (+18 bp)")
    ax.bar(x,     m_pct, width=w, color="#d62728", alpha=0.88, label="Syntenic MYC/USF1 (-30 bp)")
    ax.bar(x + w, c_pct, width=w, color="#1f77b4", alpha=0.88, label="Any Exact CACGTG E-box")
    for xi, (bv, mv, cv) in enumerate(zip(b_pct, m_pct, c_pct)):
        ax.text(xi - w, bv + 2, f"{bv:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xi,     mv + 2, f"{mv:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xi + w, cv + 2, f"{cv:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in grps], fontsize=8.3)
    ax.set_ylim(0, 115)
    ax.set_ylabel("% of Species Retaining Element in PPRC1", fontsize=9)
    ax.set_title("B. Size vs. Phylogeny Crucible: Tiny Non-Rodents vs. Large Rodents", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: All-Placentals vs Non-Rodents vs Within-Rodents Correlation Comparison
    ax = axes[1, 0]
    feats = ["cpg_oe", "BANP_sites", "has_banp_syntenic", "MYC_sites", "has_myc_syntenic", "CREB1_sites"]
    flbls = ["CpG O/E", "BANP sites", "BANP (+18 syn)", "MYC sites", "MYC (-30 syn)", "CREB1 sites"]
    x2 = np.arange(len(feats)); w2 = 0.25
    r_all = [stats["all_placentals"].get(f, {}).get("rho_div", 0.0) for f in feats]
    r_nr  = [stats["non_rodents"].get(f, {}).get("rho_div", 0.0) for f in feats]
    r_rod = [stats["rodents_only"].get(f, {}).get("rho_div", 0.0) for f in feats]
    ax.bar(x2 - w2, r_all, width=w2, color="#333333", alpha=0.88, label=f"All Placentals (n={len(placentals)})")
    ax.bar(x2,      r_nr,  width=w2, color="#1f77b4", alpha=0.88, label=f"Non-Rodents Only (n={len(non_rodents)})")
    ax.bar(x2 + w2, r_rod, width=w2, color="#d62728", alpha=0.88, label=f"Rodents Only (n={len(rodents)})")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x2); ax.set_xticklabels(flbls, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(-0.6, 0.9)
    ax.set_ylabel("Spearman rho with Lifetime Divisions", fontsize=9)
    ax.set_title("C. Does Scaling Survive Within Clades (Removing Rodent Confound)?", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Cassette Architecture Across Body Mass (ALL Placentals sorted by Mass, colored by Clade!)
    ax = axes[1, 1]
    psort = sorted(placentals, key=lambda r: r["mass_g"])
    ys = np.arange(len(psort))
    for i, r in enumerate(psort):
        col = clade_colors.get(r["superclade"], "#555555")
        ax.scatter(0, i, s=42, color=col, marker="s")
        # Plot cassette elements presence: ZNF143>=2, BANP_syn, MYC_syn, CpG>=0.85
        ax.scatter(1, i, s=46 if r["ZNF143_sites"] >= 2 else 14, color="#ff7f0e" if r["ZNF143_sites"] >= 2 else "#e0e0e0")
        ax.scatter(2, i, s=46 if r["has_banp_syntenic"] else 14, color="#2ca02c" if r["has_banp_syntenic"] else "#e0e0e0")
        ax.scatter(3, i, s=46 if r["has_myc_syntenic"] else 14,  color="#d62728" if r["has_myc_syntenic"] else "#e0e0e0")
        ax.scatter(4, i, s=46 if r["cpg_oe"] >= 0.85 else 14,     color="#1f77b4" if r["cpg_oe"] >= 0.85 else "#e0e0e0")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["Clade", "ZNF143\n(>=2)", "BANP\n(+18bp)", "MYC/USF\n(-30bp)", "CpG\n(>=0.85)"], fontsize=8.3)
    # Show every ~4th species label along y-axis
    step = max(1, len(psort) // 16)
    yt = list(range(0, len(psort), step))
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{psort[i]['common'][:18]} ({psort[i]['mass_g']/1000:.2g}kg)" for i in yt], fontsize=7.0)
    ax.set_xlim(-0.5, 4.6)
    ax.set_title(f"D. PPRC1 Cassette Across All {len(psort)} Placentals (Small -> Giant)", fontweight="bold", fontsize=9.8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fpath = os.path.join(OUT_DIR, "stage6d_pprc1_mammalian_scaling.png")
    fig.savefig(fpath, dpi=160)
    plt.close(fig)
    print(f"\nSaved Stage 6D JSON -> {jpath}", flush=True)
    print(f"Saved Stage 6D Figure -> {fpath}", flush=True)


if __name__ == "__main__":
    main()
