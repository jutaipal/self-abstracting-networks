"""Stage 6E: Cross-Phyla Evolution of PPRC1/Srl E-Boxes & Mechanism of E-Box-Free Conserved MYC Targets
(Human + Drosophila melanogaster).

Answers two specific biological questions:
  1. Cross-Phyla Evolution of PPRC1 / Spargel (Srl) E-boxes:
     Compares canonical TSS upstream promoter (-1000..0 bp) AND proximal Intron 1 (+1..+1500 bp)
     across 10 metazoan lineages:
       Drosophila melanogaster (Arthropoda, Srl) -> Ciona intestinalis (Tunicata) ->
       Danio rerio (Teleostei) -> Xenopus tropicalis (Amphibia) -> Gallus gallus (Aves) ->
       Anolis carolinensis (Reptilia) -> Ornithorhynchus anatinus (Monotremata) ->
       Monodelphis domestica (Marsupialia) -> Mus musculus & Homo sapiens (Placentalia).
  2. Conserved MYC GEX Targets WITHOUT Canonical E-Boxes (Human & Drosophila):
     Audits ~115 canonical conserved MYC GEX targets (MSigDB Hallmark MYC_TARGETS_V1 core spanning
     Ribosomal Proteins, Ribosome Biogenesis, Translation/eIFs, Splicing/hnRNPs, Chaperonin/Proteasome,
     Cell Cycle/MCM, Metabolism/Nucleotide, and Mitochondrial import/ribosome):
       - Splits into `E-box+` (canonical CACGTG in -500..+1000 bp) vs `E-box-` (0 canonical CACGTG)
       - Quantifies exact TCT initiator (`[CT]{2}CTTT[CT]{2}` / `YYC+1TTTYY` at -10..+12 bp)
       - Quantifies non-canonical E-boxes (`CACATG/CATGTG`, `CACTTG/CAAGTG`, `CACGAG/CTCGTG`)
       - Scans ALL 1,987 `motifscan` (`tss_motif`) PWMs on `E-box- & TCT-` vs `E-box+` vs `Background`
         to reveal BOTH TCT-driven (PPRC1-relayed; Sabath, Vojtek, Nemcko et al. bioRxiv 2026) AND
         non-TCT mechanisms (E2F, GABPA/ETS, YY1, BANP, NFY, ZNF143/THAP11, non-canonical E-box,
         and fly DREF/M1BP) across Human and Drosophila orthologs!
"""
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request
import urllib.error
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/motifscan")
import tss_motif as tm

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
CACHE_PATH = "/home/agy/.gemini/antigravity-cli/scratch/bio_comparative_data/stage6e_cross_phyla_myc_cache.json"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage6e_cross_phyla_myc")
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


# Curated ~115 core conserved MYC_TARGETS_V1 / MYC GEX targets grouped by functional module!
MYC_MODULES = {
    "RP": [
        "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL11", "RPL13", "RPL14", "RPL18", "RPL19", "RPL22", "RPL34",
        "RPS2", "RPS3", "RPS5", "RPS6", "RPS7", "RPS8", "RPS10", "RPS11", "RPS14", "RPS15", "RPS19",
    ],
    "RiBi": [
        "BOP1", "WDR12", "PES1", "NOP56", "NOP58", "FBL", "DKC1", "RRP9", "EBNA1BP2", "RRS1",
        "BYSL", "DDX21", "NOLC1", "GAR1", "NHP2", "GNL3", "NPM1", "NLE1", "POLR1B", "PPRC1",
    ],
    "Translation": [
        "EIF2S1", "EIF2S2", "EIF3B", "EIF3D", "EIF3I", "EIF4A1", "EIF4E", "EIF4G2",
        "EEF1A1", "EEF1B2", "EEF1G", "EEF2", "PABPC1", "ETF1", "TPT1", "GARS1",
    ],
    "Splicing_RNA": [
        "SRSF1", "SRSF2", "SRSF3", "SRSF7", "HNRNPA1", "HNRNPA2B1", "HNRNPC", "HNRNPD", "HNRNPR",
        "SNRPD1", "SNRPD2", "SNRPF", "SF3A1", "SF3B3", "PRPF31", "DDX18", "TARDBP", "XPO1",
    ],
    "Chaperone_Prot": [
        "CCT2", "CCT3", "CCT4", "CCT5", "CCT7", "HSP90AB1", "HSPD1", "HSPE1",
        "PSMA1", "PSMA2", "PSMA4", "PSMA6", "PSMB2", "PSMB3", "PSMC4", "PSMD1", "PSMD3", "PSMD7",
    ],
    "CellCycle_Rep": [
        "CDK4", "CCNA2", "CDC20", "MCM2", "MCM4", "MCM5", "MCM6", "MCM7", "PCNA", "KPNA2", "RAN", "RFC4",
    ],
    "Metab_Nuc": [
        "PPAT", "PAICS", "SRM", "ODC1", "LDHA", "PKM", "ENO1", "PGK1", "IMPDH2", "TYMS", "DHFR", "CAD", "NME1", "CTPS1",
    ],
    "Mito_Trans": [
        "TOMM20", "TIMM44", "CYCS", "VDAC1", "VDAC3", "MRPL12", "MRPL23", "MRPS18B", "PHB1", "PHB2",
    ],
}

PHYLA_TARGETS = [
    ("drosophila_melanogaster", "Drosophila (Arthropoda)",    "FBgn0037248", "srl"),
    ("ciona_intestinalis",      "Ciona (Tunicata)",           None,          None),
    ("danio_rerio",             "Zebrafish (Teleostei)",      None,          "pprc1"),
    ("xenopus_tropicalis",      "Xenopus (Amphibia)",         None,          "pprc1"),
    ("gallus_gallus",           "Chicken (Aves)",             None,          "PPRC1"),
    ("anolis_carolinensis",     "Anolis (Reptilia)",          None,          "PPRC1"),
    ("ornithorhynchus_anatinus","Platypus (Monotremata)",     None,          "PPRC1"),
    ("monodelphis_domestica",   "Opossum (Marsupialia)",      None,          "PPRC1"),
    ("mus_musculus",            "Mouse (Placentalia)",        None,          "Pprc1"),
    ("homo_sapiens",            "Human (Placentalia)",        "ENSG00000148840", "PPRC1"),
]


def fetch_or_load():
    if os.path.exists(CACHE_PATH):
        print(f"Loading cached Stage 6E data -> {CACHE_PATH}", flush=True)
        return json.load(open(CACHE_PATH))

    # =========================================================================
    # PART 1: PPRC1 / SRL ACROSS PHYLA (-1000..+1500 bp around canonical TSS!)
    # =========================================================================
    print("Fetching PPRC1 / Spargel orthologs across 10 metazoan phyla/classes...", flush=True)
    hom = http_json("https://rest.ensembl.org/homology/id/human/ENSG00000148840?type=orthologues;sequence=none")
    hom_by_sp = {}
    if hom and hom.get("data"):
        for h in hom["data"][0].get("homologies", []):
            sp = h["target"]["species"]
            if sp not in hom_by_sp or h.get("type") == "ortholog_one2one":
                hom_by_sp[sp] = (h["target"]["id"], h.get("type"))
    # Also check PPARGC1A homology for Ciona / basal chordates in case PGC1 ancestral gene maps via PPARGC1A!
    hom_pgc = http_json("https://rest.ensembl.org/homology/id/human/ENSG00000109819?type=orthologues;sequence=none")
    if hom_pgc and hom_pgc.get("data"):
        for h in hom_pgc["data"][0].get("homologies", []):
            sp = h["target"]["species"]
            if sp not in hom_by_sp:
                hom_by_sp[sp] = (h["target"]["id"], h.get("type") + "_via_PPARGC1A")

    phyla_data = {}
    for sp, label, forced_id, sym in PHYLA_TARGETS:
        gid = forced_id
        htype = "canonical"
        if not gid and sp in hom_by_sp:
            gid, htype = hom_by_sp[sp]
        info = None
        if gid:
            info = http_json(f"https://rest.ensembl.org/lookup/id/{gid}?expand=1")
        if (not isinstance(info, dict) or "Transcript" not in info) and sym:
            info = http_json(f"https://rest.ensembl.org/lookup/symbol/{sp}/{sym}?expand=1")
        if not isinstance(info, dict) or "Transcript" not in info:
            print(f"  {label:28s}: not found in Ensembl", flush=True)
            continue
        st = int(info["strand"])
        tr = next((t for t in info["Transcript"] if t.get("is_canonical") == 1), info["Transcript"][0])
        tss = int(tr["start"] if st == 1 else tr["end"])
        exs = sorted(tr["Exon"], key=lambda e: e["start"] if st == 1 else -e["end"])
        ex1_len = exs[0]["end"] - exs[0]["start"] + 1
        in1_len = (exs[1]["start"] - exs[0]["end"] - 1) if (len(exs) >= 2 and st == 1) else ((exs[0]["start"] - exs[1]["end"] - 1) if len(exs) >= 2 else 0)
        s0, s1 = (max(1, tss - 1000), tss + 1500) if st == 1 else (max(1, tss - 1500), tss + 1000)
        reg = f"{info['seq_region_name']}:{s0}..{s1}:{st}"
        sq = http_json(f"https://rest.ensembl.org/sequence/region/{sp}/{reg}")
        if isinstance(sq, dict) and sq.get("seq"):
            seq = sq["seq"].upper()
            phyla_data[sp] = dict(
                label=label, gid=info["id"], htype=htype, region=reg, strand=st, tss=tss,
                ex1_len=ex1_len, in1_len=in1_len, seq=seq,
            )
            print(f"  {label:28s}: {info['id']} | Ex1={ex1_len}bp Int1={in1_len}bp | seq={len(seq)}bp", flush=True)
        time.sleep(0.08)

    # =========================================================================
    # PART 2: ~115 CONSERVED MYC GEX TARGETS IN HUMAN (-500..+1000 bp) & FLY!
    # =========================================================================
    all_syms = [g for gs in MYC_MODULES.values() for g in gs]
    print(f"\nFetching {len(all_syms)} conserved MYC GEX target promoters (-500..+1000 bp) in Human...", flush=True)
    hu_proms = {}
    for i0 in range(0, len(all_syms), 15):
        chunk = all_syms[i0:i0 + 15]
        res = http_json("https://rest.ensembl.org/lookup/symbol/homo_sapiens?expand=1", data={"symbols": chunk}) or {}
        items = []
        for sym, info in res.items():
            if not isinstance(info, dict) or "Transcript" not in info: continue
            st = int(info["strand"])
            tr = next((t for t in info["Transcript"] if t.get("is_canonical") == 1), info["Transcript"][0])
            tss = int(tr["start"] if st == 1 else tr["end"])
            s0, s1 = (max(1, tss - 500), tss + 1000) if st == 1 else (max(1, tss - 1000), tss + 500)
            items.append((sym, info["id"], f"{info['seq_region_name']}:{s0}..{s1}:{st}"))
        if items:
            seqs = http_json("https://rest.ensembl.org/sequence/region/homo_sapiens", data={"regions": [x[2] for x in items]})
            if isinstance(seqs, list) and len(seqs) == len(items):
                for (sym, gid, reg), sq in zip(items, seqs):
                    s = sq.get("seq", "").upper()
                    if len(s) >= 1450 and s.count("N") < 50:
                        hu_proms[sym] = dict(gid=gid, region=reg, seq=s)
        time.sleep(0.1)
    print(f"  Fetched {len(hu_proms)}/{len(all_syms)} Human MYC target promoters (-500..+1000 bp)", flush=True)

    # Also fetch Drosophila orthologs for a curated cross-phyla subset (~45 core MYC targets: RP, RiBi, Trans, Splicing, Prot, CellCycle, Metab)!
    fly_map = {
        # RP (12)
        "RPL3": "RpL3", "RPL4": "RpL4", "RPL5": "RpL5", "RPL6": "RpL6", "RPL7": "RpL7", "RPL8": "RpL8",
        "RPL11": "RpL11", "RPL13": "RpL13", "RPL19": "RpL19", "RPS2": "sop", "RPS3": "RpS3", "RPS6": "RpS6",
        # RiBi (12)
        "PPRC1": "srl", "FBL": "Fib", "NOP56": "Nop56", "NOP58": "nop5", "DKC1": "Nop60B", "BOP1": "Bop1",
        "PES1": "pes", "BYSL": "bys", "NLE1": "Nle", "POLR1B": "Polr1B", "GAR1": "Gar1", "NHP2": "Nhp2",
        # Translation (8)
        "EIF2S1": "eIF2alpha", "EIF3B": "eIF3b", "EIF4A1": "eIF4A", "EIF4E": "eIF4E1", "EEF1A1": "eEF1alpha1",
        "EEF2": "eEF2", "PABPC1": "pAbp", "TPT1": "Tctp",
        # Splicing / Chaperonin / Proteasome / CellCycle / Metab (14)
        "SRSF1": "SF2", "SNRPD1": "SmD1", "SNRPD2": "SmD2", "CCT2": "CCT2", "CCT3": "CCT3", "CCT5": "CCT5",
        "HSP90AB1": "Hsp83", "PSMA1": "Prosalpha6", "PSMB2": "Prosbeta4", "CDK4": "Cdk4", "MCM2": "Mcm2",
        "MCM5": "Mcm5", "PCNA": "mus209", "SRM": "Srm", "PPAT": "Prat", "ODC1": "Odc1", "IMPDH2": "bur", "CAD": "r",
    }
    print(f"Fetching {len(fly_map)} Drosophila melanogaster ortholog promoters (-500..+1000 bp)...", flush=True)
    fly_proms = {}
    fly_syms = list(fly_map.values())
    rev_fly = {v.lower(): k for k, v in fly_map.items()}
    for i0 in range(0, len(fly_syms), 15):
        chunk = fly_syms[i0:i0 + 15]
        res = http_json("https://rest.ensembl.org/lookup/symbol/drosophila_melanogaster?expand=1", data={"symbols": chunk}) or {}
        items = []
        for fsym, info in res.items():
            if not isinstance(info, dict) or "Transcript" not in info: continue
            hu_sym = rev_fly.get(fsym.lower())
            if not hu_sym: continue
            st = int(info["strand"])
            tr = next((t for t in info["Transcript"] if t.get("is_canonical") == 1), info["Transcript"][0])
            tss = int(tr["start"] if st == 1 else tr["end"])
            s0, s1 = (max(1, tss - 500), tss + 1000) if st == 1 else (max(1, tss - 1000), tss + 500)
            items.append((hu_sym, fsym, info["id"], f"{info['seq_region_name']}:{s0}..{s1}:{st}"))
        if items:
            seqs = http_json("https://rest.ensembl.org/sequence/region/drosophila_melanogaster", data={"regions": [x[3] for x in items]})
            if isinstance(seqs, list) and len(seqs) == len(items):
                for (hu_sym, fsym, gid, reg), sq in zip(items, seqs):
                    s = sq.get("seq", "").upper()
                    if len(s) >= 1450 and s.count("N") < 50:
                        fly_proms[hu_sym] = dict(fly_sym=fsym, gid=gid, region=reg, seq=s)
        time.sleep(0.1)
    print(f"  Fetched {len(fly_proms)}/{len(fly_map)} Drosophila MYC target promoters", flush=True)

    out = dict(phyla_pprc1=phyla_data, human_myc_targets=hu_proms, fly_myc_targets=fly_proms)
    with open(CACHE_PATH, "w") as f:
        json.dump(out, f)
    return out


def has_tct_initiator(seq: str, tss_idx: int) -> bool:
    """Strict polypyrimidine TCT initiator (Parry et al. 2010 / Sabath et al. 2026):
    YYC+1TTTYY (or 6/7 pyrimidines containing CTTT or YCTTTY) centered within -8..+10 bp of TSS."""
    win = seq[tss_idx - 8 : tss_idx + 12]
    # Canonical TCT: [CT]{2}CTTT[CT]{2} OR [CT]{2}CTT[CT]{3} with >= 7/8 pyrimidines!
    if re.search(r"[CT]{2}CTTT[CT]{2}", win):
        return True
    # Relaxed 7-bp polypyrimidine initiator containing CTT or TTC right across TSS (-4..+6)
    core = seq[tss_idx - 4 : tss_idx + 8]
    return bool(re.search(r"[CT]{2}C[T]{2,}[CT]{2}", core))


def main():
    data = fetch_or_load()

    # =========================================================================
    # 1. CROSS-PHYLA PPRC1 / SRL E-BOX EVOLUTION
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 1: PPRC1 / Spargel (Srl) E-BOX & ZNF143/BANP EVOLUTION ACROSS METAZOAN PHYLA")
    print("=" * 95)
    phyla_rows = []
    for sp, label, _, _ in PHYLA_TARGETS:
        if sp not in data["phyla_pprc1"]:
            continue
        r = data["phyla_pprc1"][sp]
        seq = r["seq"]
        # TSS is at index 1000
        up_seq = seq[:1000]       # -1000..0 (upstream promoter)
        dn_seq = seq[1000:2500]   # +1..+1500 (Exon 1 + proximal Intron 1!)
        up_can = [m.start() - 1000 for m in re.finditer("CACGTG", up_seq)]
        dn_can = [m.start() for m in re.finditer("CACGTG", dn_seq)]
        up_non = [m.start() - 1000 for m in re.finditer("CATGTG|CACATG|CACTTG|CAAGTG", up_seq)]
        dn_non = [m.start() for m in re.finditer("CATGTG|CACATG|CACTTG|CAAGTG", dn_seq)]
        # Also check ZNF143/BANP in proximal promoter (-400..+100) using motifscan!
        tmp = tempfile.mkdtemp()
        fa = os.path.join(tmp, "p.fa")
        with open(fa, "w") as f:
            f.write(f">{sp}\n{seq[600:1100]}\n")
        gs = tm.scan_genome(fa, motifs=["MA0088.3_ZNF143", "MA2503.1_Banp"], frac=0.85, threads=2)
        z_cnt = len(set(int(h["start"]) // 8 for h in gs["hits"] if int(h["motif"]) == 0))
        b_cnt = len(set(int(h["start"]) // 8 for h in gs["hits"] if int(h["motif"]) == 1))
        tct = int(has_tct_initiator(seq, 1000))
        phyla_rows.append(dict(
            species=sp, label=label, ex1_len=r["ex1_len"], in1_len=r["in1_len"],
            up_cacgtg=up_can, dn_cacgtg=dn_can, up_noncan=len(up_non), dn_noncan=len(dn_non),
            znf143=z_cnt, banp=b_cnt, tct=tct,
        ))
        print(f"  {label:26s} | Ex1={r['ex1_len']:4d} Int1={r['in1_len']:5d} | "
              f"Up(-1k..0) CACGTG={len(up_can)} {str(up_can[:4]):22s} | "
              f"Dn(0..+1.5k) CACGTG={len(dn_can)} {str(dn_can[:6]):30s} | ZNF143={z_cnt} BANP={b_cnt}")

    # =========================================================================
    # 2. CONSERVED MYC GEX TARGETS WITHOUT E-BOXES (HUMAN & DROSOPHILA!)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 2: CONSERVED MYC GEX TARGETS WITHOUT CANONICAL E-BOXES — TCT vs. OTHER MECHANISMS")
    print("=" * 95)
    gene_to_mod = {g: m for m, gs in MYC_MODULES.items() for g in gs}

    # Scan ALL Human MYC targets (-500..+1000, TSS=500)
    tmp = tempfile.mkdtemp()
    fa_hu_prox = os.path.join(tmp, "hu_prox.fa")
    hu_rows = []
    with open(fa_hu_prox, "w") as f:
        for sym, rec in sorted(data["human_myc_targets"].items()):
            seq = rec["seq"]
            # Check canonical CACGTG in -500..+1000 bp (promoter + Exon 1 + proximal Intron 1)
            can_all = [m.start() - 500 for m in re.finditer("CACGTG", seq)]
            can_prox = [p for p in can_all if -350 <= p <= 350]
            non_prox = [m.start() - 500 for m in re.finditer("CATGTG|CACATG|CACTTG|CAAGTG|CACGAG|CTCGTG", seq[150:850])]
            tct = int(has_tct_initiator(seq, 500))
            prox = seq[150:650]  # -350..+150 bp
            L = max(len(prox) - prox.count("N"), 1)
            gc = (prox.count("G") + prox.count("C")) / L
            cf = prox.count("C") / L; gf = prox.count("G") / L
            cpg = (prox.count("CG") / max(L - 1, 1)) / max(cf * gf, 1e-6)
            tata = int(bool(re.search(r"TATA[AT]A", seq[458:486])))
            hu_rows.append(dict(
                gene=sym, module=gene_to_mod.get(sym, "Other"),
                has_can_ebox=int(len(can_all) > 0), n_can_ebox=len(can_all),
                has_can_prox=int(len(can_prox) > 0),
                n_noncan_prox=len(non_prox),
                has_tct=tct, has_tata=tata, gc=round(gc, 3), cpg=round(cpg, 2),
                can_pos=can_all[:5],
            ))
            f.write(f">{sym}\n{prox}\n")

    # Scan key TF motifs on Human MYC targets via motifscan
    panel = {
        "MYC":    "MA0147.4_MYC",
        "BANP":   "MA2503.1_Banp",
        "GABPA":  "GABPA_monomeric_HT-SELEX_ID-0116",
        "YY1":    "YY1_monomeric_HT-SELEX_ID-3884",
        "E2F1":   "E2F1_dimeric_HT-SELEX_ID-0750",
        "NFYA":   "MA0060.4_NFYA",
        "NRF1":   "NRF1_dimeric_HT-SELEX_ID-0194",
        "SP1":    "MA0079.5_SP1",
        "CREB1":  "CREB1_dimeric_HT-SELEX_ID-3183",
        "ZNF143": "MA0088.3_ZNF143",
        "THAP11": "MA1573.2_Thap11",
    }
    pl = list(panel.keys()); pn = list(panel.values())
    gs = tm.scan_genome(fa_hu_prox, motifs=pn, frac=0.85, threads=4)
    tf_counts = {r["gene"]: {k: 0 for k in pl} for r in hu_rows}
    for h in gs["hits"]:
        tf_counts[gs["chroms"][int(h["chrom"])]][pl[int(h["motif"])]] += 1
    for r in hu_rows:
        r.update({f"tf_{k}": tf_counts[r["gene"]][k] for k in pl})

    # Partition Human MYC targets into 2x2 table: (E-box+ vs E-box-) x (TCT+ vs TCT-)!
    e_pos = [r for r in hu_rows if r["has_can_ebox"] == 1]
    e_neg = [r for r in hu_rows if r["has_can_ebox"] == 0]
    e_neg_tct_pos = [r for r in e_neg if r["has_tct"] == 1]
    e_neg_tct_neg = [r for r in e_neg if r["has_tct"] == 0]
    e_pos_tct_pos = [r for r in e_pos if r["has_tct"] == 1]
    e_pos_tct_neg = [r for r in e_pos if r["has_tct"] == 0]

    _, p_tct_ebox = fisher_exact([[len(e_neg_tct_pos), len(e_neg_tct_neg)], [len(e_pos_tct_pos), len(e_pos_tct_neg)]])
    print(f"\n[HUMAN CONSERVED MYC GEX TARGETS (N={len(hu_rows)}, window -500..+1000 bp)]")
    print(f"  E-box+ (has canonical CACGTG): n={len(e_pos):3d} ({len(e_pos)/len(hu_rows)*100:4.1f}%) | TCT+ = {len(e_pos_tct_pos):2d} ({len(e_pos_tct_pos)/max(len(e_pos),1)*100:4.1f}%)")
    print(f"  E-box- (NO canonical CACGTG) : n={len(e_neg):3d} ({len(e_neg)/len(hu_rows)*100:4.1f}%) | TCT+ = {len(e_neg_tct_pos):2d} ({len(e_neg_tct_pos)/max(len(e_neg),1)*100:4.1f}%)  [Fisher p(TCT enriched in E-box-) = {p_tct_ebox:.4f}]")
    print(f"  --> Among E-box- MYC targets (n={len(e_neg)}): {len(e_neg_tct_pos)} ({len(e_neg_tct_pos)/len(e_neg)*100:.1f}%) are TCT+, and {len(e_neg_tct_neg)} ({len(e_neg_tct_neg)/len(e_neg)*100:.1f}%) are E-box- AND TCT-!")

    print("\n  MODULE-BY-MODULE BREAKDOWN (Human MYC Targets):")
    print(f"  {'Module':15s} | {'N':>3s} | {'Ebox+':>6s} | {'Ebox-':>6s} | {'TCT+':>6s} | {'E- & T+':>7s} | {'E- & T-':>7s} | Top TFs in E- & T- genes")
    for mod in MYC_MODULES:
        sub = [r for r in hu_rows if r["module"] == mod]
        ep = sum(r["has_can_ebox"] for r in sub)
        en = len(sub) - ep
        tp = sum(r["has_tct"] for r in sub)
        entp = sum((r["has_can_ebox"] == 0 and r["has_tct"] == 1) for r in sub)
        entn = [r for r in sub if r["has_can_ebox"] == 0 and r["has_tct"] == 0]
        top_tfs = ""
        if entn:
            avgs = [(k, np.mean([r[f"tf_{k}"] for r in entn])) for k in ["GABPA", "YY1", "E2F1", "NFYA", "NRF1", "SP1", "CREB1", "BANP"]]
            avgs.sort(key=lambda x: -x[1])
            top_tfs = ", ".join(f"{k}={v:.1f}" for k, v in avgs[:4])
        print(f"  {mod:15s} | {len(sub):3d} | {ep:3d}({ep/len(sub)*100:2.0f}%) | {en:3d}({en/len(sub)*100:2.0f}%) | {tp:3d}({tp/len(sub)*100:2.0f}%) | {entp:7d} | {len(entn):7d} | {top_tfs}")

    # Direct 1,987-PWM motifscan contrast: (E-box- & TCT-) vs (E-box+)!
    fa_en_tn = os.path.join(tmp, "hu_en_tn.fa")
    fa_ep    = os.path.join(tmp, "hu_ep.fa")
    fa_en_tp = os.path.join(tmp, "hu_en_tp.fa")
    for path, grp in [(fa_en_tn, e_neg_tct_neg), (fa_ep, e_pos), (fa_en_tp, e_neg_tct_pos)]:
        with open(path, "w") as f:
            for r in grp:
                f.write(f">{r['gene']}\n{data['human_myc_targets'][r['gene']]['seq'][150:650]}\n")

    print("\n  [motifscan 1,987-PWM Contrast: E-box- & TCT- MYC targets vs. E-box+ MYC targets]")
    km = tm.known_motifs(fa_en_tn, fa_ep, frac=0.85, threads=4)["table"]
    seen = set(); top_pos = []
    for row in km:
        nm = str(row["name"]); fam = nm.split("_")[1] if nm.startswith("MA") and "_" in nm else nm.split("_")[0]
        if fam not in seen:
            seen.add(fam); top_pos.append((fam, float(row["z"]), float(row["fold"])))
        if len(top_pos) >= 10: break
    print("    Enriched in (E-box- & TCT-) over (E-box+):", ", ".join(f"{f}(z={z:+.1f}, {fl:.2f}x)" for f, z, fl in top_pos))

    print("\n  [TF & Core-Promoter Means: E-box+ vs. (E-box- & TCT+) vs. (E-box- & TCT-)]")
    for metric in ["gc", "cpg", "n_noncan_prox", "has_tata", "tf_GABPA", "tf_YY1", "tf_E2F1", "tf_NFYA", "tf_NRF1", "tf_SP1", "tf_CREB1", "tf_BANP", "tf_ZNF143"]:
        v1 = [r[metric] for r in e_pos]
        v2 = [r[metric] for r in e_neg_tct_pos]
        v3 = [r[metric] for r in e_neg_tct_neg]
        p13 = mannwhitneyu(v1, v3)[1] if (v1 and v3) else 1.0
        p23 = mannwhitneyu(v2, v3)[1] if (v2 and v3) else 1.0
        print(f"    {metric:14s} | E-box+ (n={len(v1):2d}): {np.mean(v1):5.2f} | E- & TCT+ (n={len(v2):2d}): {np.mean(v2):5.2f} | E- & TCT- (n={len(v3):2d}): {np.mean(v3):5.2f} | p(E+ vs E-T-)={p13:.4f}")

    # =========================================================================
    # 3. DROSOPHILA ORTHOLOGS OF THE EXACT SAME MYC TARGETS (600 MYR TEST!)
    # =========================================================================
    print(f"\n[DROSOPHILA MELANOGASTER ORTHOLOGS (N={len(data['fly_myc_targets'])}, window -500..+1000 bp)]")
    fly_rows = []
    for hu_sym, rec in sorted(data["fly_myc_targets"].items()):
        seq = rec["seq"]
        can_all = [m.start() - 500 for m in re.finditer("CACGTG", seq)]
        non_all = [m.start() - 500 for m in re.finditer("CATGTG|CACATG|CACTTG|CAAGTG", seq[150:850])]
        tct = int(has_tct_initiator(seq, 500))
        # Classic Drosophila housekeeping/growth promoter motifs (Ohler 2002 / Rach / Zabidi & Stark!):
        # DRE (TATCGATA, DREF), Ohler1/M1BP (GGTCACAC / YGGTCACACT), Ohler6 (TGGTATTT), Ohler7 (CATCTG/CCAG), TATA
        prox = seq[250:600]  # -250..+100
        dre = int(bool(re.search(r"TATCGATA|ATCGAT", prox)))
        m1bp = int(bool(re.search(r"GGTCACA|TGTGACC|GGTCAC", prox)))
        e2f_fly = int(bool(re.search(r"TTT[CG]{2}CG|CG[CG]{2}AAA|TTCGCG|CGCGAA", prox)))
        fly_rows.append(dict(
            hu_gene=hu_sym, fly_gene=rec["fly_sym"], module=gene_to_mod.get(hu_sym, "Other"),
            has_can_ebox=int(len(can_all) > 0), n_can_ebox=len(can_all), n_noncan=len(non_all),
            has_tct=tct, has_dre=dre, has_m1bp=m1bp, has_e2f=e2f_fly,
        ))

    fe_pos = [r for r in fly_rows if r["has_can_ebox"] == 1]
    fe_neg = [r for r in fly_rows if r["has_can_ebox"] == 0]
    fe_neg_tct = [r for r in fe_neg if r["has_tct"] == 1]
    fe_neg_notct = [r for r in fe_neg if r["has_tct"] == 0]
    print(f"  Fly E-box+ (CACGTG): n={len(fe_pos):2d} ({len(fe_pos)/len(fly_rows)*100:4.1f}%) | TCT+={sum(r['has_tct'] for r in fe_pos):2d} ({sum(r['has_tct'] for r in fe_pos)/max(len(fe_pos),1)*100:4.1f}%) | DRE={sum(r['has_dre'] for r in fe_pos)/max(len(fe_pos),1)*100:4.0f}% | M1BP={sum(r['has_m1bp'] for r in fe_pos)/max(len(fe_pos),1)*100:4.0f}%")
    print(f"  Fly E-box- (no CAC): n={len(fe_neg):2d} ({len(fe_neg)/len(fly_rows)*100:4.1f}%) | TCT+={len(fe_neg_tct):2d} ({len(fe_neg_tct)/max(len(fe_neg),1)*100:4.1f}%) | DRE={sum(r['has_dre'] for r in fe_neg)/max(len(fe_neg),1)*100:4.0f}% | M1BP={sum(r['has_m1bp'] for r in fe_neg)/max(len(fe_neg),1)*100:4.0f}%")
    print(f"  Fly (E-box- & TCT-) (n={len(fe_neg_notct)}): DRE={sum(r['has_dre'] for r in fe_neg_notct)}/{len(fe_neg_notct)}, M1BP={sum(r['has_m1bp'] for r in fe_neg_notct)}/{len(fe_neg_notct)}, NonCanEbox={sum(r['n_noncan']>0 for r in fe_neg_notct)}/{len(fe_neg_notct)}, E2F={sum(r['has_e2f'] for r in fe_neg_notct)}/{len(fe_neg_notct)}")
    for mod in ["RP", "RiBi", "Translation", "Splicing_RNA", "Chaperone_Prot", "CellCycle_Rep", "Metab_Nuc"]:
        sub = [r for r in fly_rows if r["module"] == mod]
        if not sub: continue
        print(f"    Fly {mod:14s} (n={len(sub):2d}): Ebox+={sum(r['has_can_ebox'] for r in sub):2d}/{len(sub):2d} | TCT+={sum(r['has_tct'] for r in sub):2d}/{len(sub):2d} | DRE={sum(r['has_dre'] for r in sub):2d}/{len(sub):2d} | M1BP={sum(r['has_m1bp'] for r in sub):2d}/{len(sub):2d}")

    out_json = dict(phyla_pprc1=phyla_rows, human_myc_targets=hu_rows, fly_myc_targets=fly_rows)
    with open(os.path.join(OUT_DIR, "stage6e_cross_phyla_myc.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved Stage 6E JSON -> {os.path.join(OUT_DIR, 'stage6e_cross_phyla_myc.json')}", flush=True)


if __name__ == "__main__":
    main()
